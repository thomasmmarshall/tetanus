//! E05 native K-block correctness and buffer boundary checks.

use tetanus_cli::metal_decode::{DecodeError, PackedFormat, PackedShape};

#[test]
fn packed_spans_include_row_gaps_but_no_trailing_padding() {
    let q4k = PackedShape::new(PackedFormat::Q4K, 7, 512, 289).unwrap();
    assert_eq!(q4k.weight_span(), 6 * 289 + 288);
    let shape = PackedShape::new(PackedFormat::Q6K, 7, 512, 421).unwrap();
    let offsets = [1, 4, 8];
    let lengths = [6 * 421 + 420 + 1, 4 + 512 * 4, 8 + 7 * 4];
    assert_eq!(
        shape.binding_ranges(offsets, lengths),
        Ok([1..lengths[0], 4..lengths[1], 8..lengths[2]])
    );
    for i in 0..3 {
        let mut short = lengths;
        short[i] -= 1;
        assert_eq!(
            shape.binding_ranges(offsets, short),
            Err(DecodeError::ShortBinding(i))
        );
    }
    for i in 1..3 {
        let mut misaligned = offsets;
        misaligned[i] += 1;
        assert_eq!(
            shape.binding_ranges(misaligned, lengths),
            Err(DecodeError::MisalignedBinding(i))
        );
    }
    assert_eq!(
        shape.binding_ranges([usize::MAX, 4, 8], lengths),
        Err(DecodeError::ShortBinding(0))
    );
}

#[test]
fn invalid_block_widths_strides_and_overflow_are_rejected() {
    for format in [PackedFormat::Q4K, PackedFormat::Q6K] {
        let stride = format.block_bytes();
        for (rows, columns, row_stride) in [
            (0, 256, stride),
            (1, 0, stride),
            (1, 255, stride),
            (1, 257, stride),
            (1, 256, stride - 1),
            (2, 256, usize::MAX),
            (usize::MAX, 256, stride),
        ] {
            assert_eq!(
                PackedShape::new(format, rows, columns, row_stride),
                Err(DecodeError::InvalidShape)
            );
        }
    }
}

#[cfg(target_os = "macos")]
#[path = "packed/gpu.rs"]
mod gpu;

#[path = "packed/fixture.rs"]
mod fixture;

#[test]
fn synthetic_controls_have_exact_finite_scalar_sums() {
    let mut counts = [0; 2];
    for case in fixture::cases() {
        let index = usize::from(case.format == PackedFormat::Q6K);
        counts[index] += case.rows;
        assert_eq!(case.packed.len(), case.shape.weight_span());
        assert!(case.expected().iter().all(|value| value.is_finite()));
    }
    assert_eq!(counts, [126, 126]);
}

#[test]
fn embedding_spans_validate_the_full_table_and_every_token_before_dispatch() {
    let shape = PackedShape::new(PackedFormat::Q6K, 43, 512, 421).unwrap();
    let offsets = [1, 4];
    let lengths = [1 + 42 * 421 + 420, 4 + 3 * 512 * 4];
    assert_eq!(
        shape.embedding_ranges(&[0, 42, 42], offsets, lengths),
        Ok([1..lengths[0], 4..lengths[1]])
    );
    assert_eq!(
        shape.embedding_ranges(&[0], offsets, [lengths[0] - 1, lengths[1]]),
        Err(DecodeError::ShortBinding(0))
    );
    assert_eq!(
        shape.embedding_ranges(&[0, 42, 42], offsets, [lengths[0], lengths[1] - 1]),
        Err(DecodeError::ShortBinding(1))
    );
    assert_eq!(
        shape.embedding_ranges(&[0, 43, u32::MAX], offsets, lengths),
        Err(DecodeError::RowOutOfBounds(43))
    );
    assert_eq!(
        shape.embedding_ranges(&[u32::MAX], offsets, lengths),
        Err(DecodeError::RowOutOfBounds(u32::MAX))
    );
    assert_eq!(
        shape.embedding_ranges(&[], offsets, lengths),
        Err(DecodeError::InvalidShape)
    );
    assert_eq!(
        shape.embedding_ranges(&[42], [1, 2], lengths),
        Err(DecodeError::MisalignedBinding(1))
    );
    assert_eq!(
        shape.embedding_ranges(&[42], [usize::MAX, 4], [usize::MAX, lengths[1]]),
        Err(DecodeError::ShortBinding(0))
    );
    assert_eq!(
        shape.embedding_ranges(&[42], [1, usize::MAX & !3], [lengths[0], usize::MAX]),
        Err(DecodeError::ShortBinding(1))
    );
}
