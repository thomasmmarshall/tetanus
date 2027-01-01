use tetanus_reference::compaction::{Error, Retained};
use tetanus_reference::ternary::Layout;

const ONE: u16 = 0x3c00;
const TWO: u16 = 0x4000;
const NEGATIVE_ZERO: u16 = 0x8000;

#[derive(Debug, PartialEq, Eq)]
struct Source {
    column: usize,
    group: usize,
    bits: u16,
}

// T01 validation excludes every negative scale except the sign bit on zero.
// For validated binary16 scales, clearing the sign bit implements numerical equality.
fn choose_scale(
    signs: &[i8],
    scales: &[u16],
    retained: &[usize],
    group_width: usize,
) -> Result<u16, (Source, Source)> {
    let source = |column| {
        let group: usize = column / group_width;
        Source {
            column,
            group,
            bits: scales[group],
        }
    };
    let mut required = retained
        .iter()
        .copied()
        .filter(|&col| signs[col] != 0)
        .map(source);
    let Some(first) = required.next() else {
        return Ok(retained.first().copied().map(source).map_or(0, |s| s.bits));
    };
    if let Some(other) = required.find(|other| first.bits & 0x7fff != other.bits & 0x7fff) {
        return Err((first, other));
    }
    Ok(first.bits)
}

fn value(code: i8, bits: u16) -> f64 {
    let scale = match bits {
        0 | NEGATIVE_ZERO => 0.0,
        ONE => 1.0,
        TWO => 2.0,
        _ => panic!("fixture scale"),
    };
    f64::from(code) * scale
}

#[test]
fn regrouping_preserves_exact_values_only_when_required_scales_agree() {
    for g in [64, 128] {
        let parent = Layout::new(1, 2 * g, g).unwrap();
        let compact = Layout::new(1, g, g).unwrap();
        for (start, scales, code_at_boundary, expected) in [
            (g, [ONE, TWO], 1, Ok(TWO)),
            (1, [ONE, TWO], 1, Err(TWO)),
            (1, [ONE, ONE], 1, Ok(ONE)),
            (1, [ONE, TWO], 0, Ok(ONE)),
            (1, [ONE, 0], 1, Err(0)),
            (1, [NEGATIVE_ZERO, 0], -1, Ok(NEGATIVE_ZERO)),
            (1, [ONE, TWO], -1, Err(TWO)),
            (1, [ONE, ONE], -1, Ok(ONE)),
        ] {
            let mut signs = vec![1; 2 * g];
            signs[g] = code_at_boundary;
            let packed = parent.pack(&signs, &scales).unwrap();
            let bytes_per_group = g / 4 + 2;
            let literal = match code_at_boundary {
                -1 => 0b0101_0110,
                0 => 0b0101_0100,
                1 => 0b0101_0101,
                _ => unreachable!(),
            };
            assert_eq!(packed[bytes_per_group], literal);
            let (signs, scales) = parent.unpack(&packed).unwrap();
            assert_eq!(parent.pack(&signs, &scales).unwrap(), packed);
            let retained = Retained::new(2 * g, (start..start + g).collect()).unwrap();
            let coordinates = retained.coordinates();
            if start == g {
                assert_eq!(retained.down_groups(g), Ok(vec![1]));
            } else {
                assert_eq!(retained.down_groups(g), Err(Error::IncompatibleGroups));
            }
            let result = choose_scale(&signs, &scales, coordinates, g);
            match expected {
                Ok(bits) => {
                    assert_eq!(result, Ok(bits));
                    let selected: Vec<_> = coordinates.iter().map(|&col| signs[col]).collect();
                    let bytes = compact.pack(&selected, &[bits]).unwrap();
                    let (copied, copied_scales) = compact.unpack(&bytes).unwrap();
                    assert_eq!(copied, selected);
                    assert_eq!(copied_scales, [bits]);
                    for (&col, &code) in coordinates.iter().zip(&copied) {
                        assert_eq!(value(code, bits), value(signs[col], scales[col / g]));
                    }
                    if start == g {
                        assert_eq!(bytes, packed[bytes_per_group..]);
                    }
                }
                Err(bits) => assert_eq!(
                    result,
                    Err((
                        Source {
                            column: 1,
                            group: 0,
                            bits: ONE
                        },
                        Source {
                            column: g,
                            group: 1,
                            bits
                        },
                    )),
                ),
            }
        }
    }
}

#[test]
fn zero_codes_leave_scale_unconstrained() {
    for g in [64, 128] {
        assert_eq!(
            choose_scale(&vec![0; 2 * g], &[NEGATIVE_ZERO, TWO], &[1, g], g),
            Ok(NEGATIVE_ZERO)
        );
        assert_eq!(choose_scale(&[], &[], &[], g), Ok(0));
    }
}

#[test]
fn source_validation_precedes_gather_even_for_excluded_slots() {
    use tetanus_reference::ternary::Error as T01Error;

    for g in [64, 128] {
        let layout = Layout::new(1, g + 1, g).unwrap();
        let mut source = vec![0; 2 * (g / 4 + 2)];
        source[0] = 0b10;
        assert_eq!(layout.unpack(&source).unwrap().0[0], -1);
        source[0] = 0b11;
        assert_eq!(layout.unpack(&source), Err(T01Error::InvalidCode));
        source[0] = 0b10;
        for invalid in [0x7c00_u16, 0x7e00, 0xbc00] {
            source[g / 4..g / 4 + 2].copy_from_slice(&invalid.to_le_bytes());
            assert_eq!(layout.unpack(&source), Err(T01Error::InvalidScale));
        }
        source[g / 4..g / 4 + 2].copy_from_slice(&ONE.to_le_bytes());
        source[g / 4 + 2] = 0b100;
        assert_eq!(layout.unpack(&source), Err(T01Error::NonzeroPadding));
    }
}
