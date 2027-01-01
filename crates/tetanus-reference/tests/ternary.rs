use tetanus_reference::ternary::{Error, Layout, Ledger, quantize};

const HALF: u16 = 0x3800;
const ONE: u16 = 0x3c00;
const TWO: u16 = 0x4000;

#[test]
fn two_short_rows_match_handwritten_bytes_and_outputs() {
    let layout = Layout::new(2, 5, 64).unwrap();
    let mut wire = [0_u8; 36];
    wire[0] = 0x91; // +1, 0, +1, -1
    wire[1] = 2; // -1 and three zero pads
    wire[17] = 0x38; // 0.5
    wire[18] = 0x06; // -1, +1, 0, 0
    wire[19] = 1;
    wire[35] = 0x40; // 2.0
    let signs = [1, 0, 1, -1, -1, -1, 1, 0, 0, 1];
    assert_eq!(layout.pack(&signs, &[HALF, TWO]).unwrap(), wire);
    let (decoded, scales) = layout.unpack(&wire).unwrap();
    assert_eq!(decoded, signs);
    assert_eq!(scales, [HALF, TWO]);
    // x = [1, -2, 3, 0, 1/2]
    let x = [ONE, 0xc000, 0x4200, 0, HALF];
    assert_eq!(layout.matvec(&wire, &x).unwrap(), [1.75, -5.0]);
}

#[test]
fn row_tails_and_scales_are_charged_per_group() {
    let layout = Layout::new(3, 129, 128).unwrap();
    assert_eq!(
        layout.ledger(),
        Ledger {
            groups_per_row: 2,
            row_bytes: 68,
            padded_slots: 381,
            code_bytes: 192,
            scale_bytes: 12,
            total_bytes: 204,
        }
    );
    assert_eq!(Layout::new(3, 129, 64).unwrap().ledger().total_bytes, 162);
    let transposed = Layout::new(129, 3, 128).unwrap();
    assert_eq!(transposed.ledger().total_bytes, 129 * 34);
    assert_eq!(Layout::new(1, 128, 128).unwrap().ledger().padded_slots, 0);
}

#[test]
fn independent_dense_products_cross_group_and_row_boundaries() {
    for width in [64, 128] {
        for columns in [width - 1, width, width + 1, width * 2 + 3] {
            let layout = Layout::new(3, columns, width).unwrap();
            let groups = columns.div_ceil(width);
            let mut signs = Vec::new();
            let mut scales = Vec::new();
            let mut dense = Vec::new();
            for row in 0..3 {
                for i in 0..columns {
                    let group = row * groups + i / width;
                    if i % width == 0 {
                        scales.push([ONE, TWO, HALF][group % 3]);
                    }
                    let q = [-1, 1, 0, 1, 1][(i + row) % 5];
                    signs.push(q);
                    dense.push(f32::from(q) * [1.0_f32, 2.0, 0.5][group % 3]);
                }
            }
            let packed = layout.pack(&signs, &scales).unwrap();
            assert_eq!(layout.unpack(&packed).unwrap(), (signs, scales));
            for position in 0..columns {
                let mut x = vec![0; columns];
                x[position] = ONE;
                let expected: Vec<_> = dense.chunks(columns).map(|row| row[position]).collect();
                assert_eq!(layout.matvec(&packed, &x).unwrap(), expected);
            }
            let sums: Vec<f32> = dense.chunks(columns).map(|row| row.iter().sum()).collect();
            assert_eq!(layout.matvec(&packed, &vec![ONE; columns]).unwrap(), sums);
        }
    }
}

#[test]
fn scale_encoding_covers_subnormal_largest_finite_and_signed_zero() {
    let layout = Layout::new(4, 1, 64).unwrap();
    let scales = [1, 0x7bff, 0, 0x8000];
    let wire = layout.pack(&[1, -1, 0, 1], &scales).unwrap();
    assert_eq!(&wire[16..18], &[1, 0]);
    assert_eq!(layout.unpack(&wire).unwrap().1, scales);
    let result = layout.matvec(&wire, &[ONE]).unwrap();
    assert_eq!(result, [2.0_f32.powi(-24), -65504.0, 0.0, 0.0]);
    // Products remain in binary32 and must not overflow at binary16 range.
    let large = layout.matvec(&wire, &[TWO]).unwrap();
    assert_eq!(large[1], -131008.0);
}

#[test]
fn thresholds_clip_and_ties_go_to_zero() {
    for value in [-1.0, -0.0, 0.0, 1.0] {
        assert_eq!(quantize(value, TWO), Ok(0));
    }
    assert_eq!(quantize(1.0 + f32::EPSILON, TWO), Ok(1));
    assert_eq!(quantize(-1.0 - f32::EPSILON, TWO), Ok(-1));
    assert_eq!(quantize(f32::MAX, HALF), Ok(1));
    assert_eq!(quantize(-f32::MAX, HALF), Ok(-1));
    assert_eq!(quantize(2.0, 0), Ok(0));
    assert_eq!(quantize(f32::NAN, ONE), Err(Error::NonFinite));
}

#[test]
fn malformed_payloads_and_wrong_dimensions_are_rejected() {
    for (rows, columns, width) in [(0, 1, 64), (1, 0, 128), (1, 1, 32)] {
        let err = Layout::new(rows, columns, width).unwrap_err();
        assert_eq!(err, Error::InvalidShape);
    }
    let overflow = Layout::new(usize::MAX, 65, 64).unwrap_err();
    assert_eq!(overflow, Error::SizeOverflow);
    let layout = Layout::new(1, 1, 64).unwrap();
    assert_eq!(layout.pack(&[2], &[ONE]), Err(Error::InvalidCode));
    assert_eq!(layout.pack(&[], &[ONE]), Err(Error::WrongLength));
    assert_eq!(layout.pack(&[1], &[]), Err(Error::WrongLength));
    assert_eq!(layout.unpack(&[0; 17]), Err(Error::WrongLength));
    assert_eq!(layout.unpack(&[0; 19]), Err(Error::WrongLength));
    assert_eq!(layout.matvec(&[0; 18], &[]), Err(Error::WrongLength));
    let mut wire = [0; 18];
    wire[0] = 3;
    assert_eq!(layout.unpack(&wire), Err(Error::InvalidCode));
    wire[0] = 4;
    assert_eq!(layout.unpack(&wire), Err(Error::NonzeroPadding));
    wire[0] = 0;
    wire[15] = 0xc0;
    assert_eq!(layout.unpack(&wire), Err(Error::InvalidCode));
}

#[test]
fn invalid_scales_and_nonfinite_activations_cannot_hide_behind_zero_codes() {
    let layout = Layout::new(1, 1, 128).unwrap();
    for bits in [0xbc00_u16, 0x8001, 0x7c00, 0xfc00, 0x7e00] {
        let mut wire = [0; 34];
        wire[32..].copy_from_slice(&bits.to_le_bytes());
        assert_eq!(layout.unpack(&wire), Err(Error::InvalidScale));
        assert_eq!(layout.pack(&[0], &[bits]), Err(Error::InvalidScale));
        assert_eq!(quantize(0.0, bits), Err(Error::InvalidScale));
    }
    for bits in [0x7c00, 0xfc00, 0x7e00] {
        assert_eq!(layout.matvec(&[0; 34], &[bits]), Err(Error::NonFinite));
    }
}
