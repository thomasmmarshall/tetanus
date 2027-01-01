use super::*;
use crate::ternary::Layout;

#[test]
fn compaction_copies_matching_projections_in_retained_order() {
    let parent = SwiGlu::new(
        2,
        3,
        vec![1., 2., 3., 4., 5., 6.],
        vec![7., 8., 9., 10., 11., 12.],
        vec![13., 14., 15., 16., 17., 18.],
    )
    .unwrap();
    let retained = Retained::new(3, vec![2, 0]).unwrap();
    let compact = parent.compact(&retained).unwrap();
    assert_eq!(retained.coordinates(), &[2, 0]);
    assert_eq!(compact.gate, [5., 6., 1., 2.]);
    assert_eq!(compact.up, [11., 12., 7., 8.]);
    assert_eq!(compact.down, [15., 13., 18., 16.]);
    assert_eq!(parent.payload_bytes(), 144);
    assert_eq!(compact.payload_bytes(), 96);
}

#[test]
fn dense_mask_matches_compact_forward() {
    let all: Vec<_> = (0..12).collect();
    // Frozen subset of a Python random.Random(16).sample(range(12), 5) permutation.
    let cases = [
        all.clone(),
        (0..4).chain(8..12).collect(),
        vec![0, 3, 8, 11, 9],
        vec![5, 7, 10, 4, 6],
        all.into_iter().rev().collect(),
    ];
    for hidden in [3, 5] {
        let weights = |offset: usize| {
            (0..12 * hidden)
                .map(|i| (((i * i + 7 * i + offset) % 37) as f64 - 18.) / 13.)
                .collect()
        };
        let parent = SwiGlu::new(hidden, 12, weights(1), weights(7), weights(19)).unwrap();
        let mut detected_removal = false;
        for coordinates in &cases {
            let retained = Retained::new(12, coordinates.clone()).unwrap();
            let compact = parent.compact(&retained).unwrap();
            assert_eq!(
                compact.payload_bytes(),
                (3 * hidden * coordinates.len() * 8) as u128
            );
            for offset in 0..4 {
                let input: Vec<_> = (0..hidden)
                    .map(|i| (((i * 3 + offset * 5) % 13) as f64 - 6.) / 5.)
                    .collect();
                let expected = parent.forward_masked(&input, &retained).unwrap();
                let actual = compact.forward(&input).unwrap();
                assert_eq!(actual.len(), hidden);
                for (a, b) in actual.iter().zip(&expected) {
                    assert!(
                        (a - b).abs() <= 1e-12 + 1e-12 * b.abs(),
                        "{coordinates:?}: {a} != {b}"
                    );
                }
                if coordinates.len() < 12 {
                    detected_removal |= parent
                        .forward(&input)
                        .unwrap()
                        .iter()
                        .zip(&expected)
                        .any(|(a, b)| (a - b).abs() > 1e-6);
                }
            }
        }
        assert!(detected_removal);
    }
}

#[test]
fn invalid_inputs_are_rejected() {
    for indices in [vec![], vec![1, 0, 1], vec![2]] {
        assert_eq!(
            Retained::new(2, indices).unwrap_err(),
            Error::InvalidCoordinates
        );
    }
    assert_eq!(
        SwiGlu::new(usize::MAX, 2, vec![], vec![], vec![]).unwrap_err(),
        Error::InvalidShape
    );
    let parent = SwiGlu::new(1, 2, vec![1.; 2], vec![1.; 2], vec![1.; 2]).unwrap();
    let wrong_parent = Retained::new(3, vec![0]).unwrap();
    assert_eq!(
        parent.compact(&wrong_parent).unwrap_err(),
        Error::InvalidShape
    );
    assert_eq!(
        parent.forward_masked(&[1.], &wrong_parent),
        Err(Error::InvalidShape)
    );
    assert_eq!(parent.forward(&[]), Err(Error::InvalidShape));
    assert_eq!(parent.forward(&[f64::NAN]), Err(Error::NonFinite));
    assert_eq!(parent.forward(&[f64::MAX]), Err(Error::NonFinite));
}

#[test]
fn packed_down_groups_keep_codes_scales_and_tail_padding() {
    let coordinates: Vec<_> = (64..128).chain(128..145).collect();
    let retained = Retained::new(145, coordinates.clone()).unwrap();
    let groups = retained.down_groups(64).unwrap();
    assert_eq!(groups, [1, 2]);
    let reordered = Retained::new(145, (64..128).chain(0..64).chain(128..145).collect()).unwrap();
    assert_eq!(reordered.down_groups(64).unwrap(), [1, 0, 2]);

    let parent = Layout::new(2, 145, 64).unwrap();
    let compact = Layout::new(2, coordinates.len(), 64).unwrap();
    let signs: Vec<_> = (0..290).map(|i| (i % 3) as i8 - 1).collect();
    let scales = [0x3800, 0x3c00, 0x4000, 0x4200, 0x4400, 0x4500];
    let packed = parent.pack(&signs, &scales).unwrap();
    let block_bytes = parent.ledger().row_bytes / parent.ledger().groups_per_row;
    let sliced: Vec<_> = packed
        .chunks_exact(parent.ledger().row_bytes)
        .flat_map(|row| {
            groups
                .iter()
                .flat_map(|&g| &row[g * block_bytes..(g + 1) * block_bytes])
        })
        .copied()
        .collect();
    let (actual_signs, actual_scales) = compact.unpack(&sliced).unwrap();
    let expected_signs: Vec<_> = signs
        .as_chunks::<145>()
        .0
        .iter()
        .flat_map(|row| coordinates.iter().map(|&i| row[i]))
        .collect();
    assert_eq!(actual_signs, expected_signs);
    assert_eq!(actual_scales, [0x3c00, 0x4000, 0x4400, 0x4500]);
    assert_eq!(parent.ledger().padded_slots, 94);
    assert_eq!(compact.ledger().padded_slots, 94);
    assert_eq!(parent.ledger().total_bytes, 108);
    assert_eq!(compact.ledger().total_bytes, 72);

    let mut dense_activations = vec![0; 145];
    for &coordinate in &coordinates {
        dense_activations[coordinate] = if coordinate % 2 == 0 { 0x3c00 } else { 0xb800 };
    }
    let compact_activations: Vec<_> = coordinates
        .iter()
        .map(|&coordinate| dense_activations[coordinate])
        .collect();
    assert_eq!(
        compact.matvec(&sliced, &compact_activations).unwrap(),
        parent.matvec(&packed, &dense_activations).unwrap()
    );
}

#[test]
fn packed_groups_reject_requantization() {
    for indices in [
        (1..65).collect(),
        (0..63).collect(),
        (0..64).rev().collect(),
        (128..145).chain(0..64).collect(),
        (128..144).collect(),
    ] {
        assert_eq!(
            Retained::new(145, indices).unwrap().down_groups(64),
            Err(Error::IncompatibleGroups)
        );
    }
    assert_eq!(
        Retained::new(3, vec![0]).unwrap().down_groups(0),
        Err(Error::IncompatibleGroups)
    );
}
