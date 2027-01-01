#[path = "support/rollout_logits.rs"]
mod rollout_logits;

use rollout_logits::logits;
use std::{mem::size_of_val, ops::Range};

const VOCAB: usize = 151_936;
const ROW_BYTES: usize = VOCAB * size_of::<f32>();
const PREFIX: usize = 2 * size_of::<f32>();
const FULL: Range<usize> = PREFIX..PREFIX + 3 * ROW_BYTES;

fn active(position: usize) -> Range<usize> {
    let start = PREFIX + position * ROW_BYTES;
    start..start + ROW_BYTES
}

fn bytes(values: &[f32]) -> &[u8] {
    // SAFETY: F32 values contain no padding. This byte view is bounded by
    // the initialized F32 slice and shares its lifetime and immutability.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), size_of_val(values)) }
}

#[cfg(target_endian = "little")]
#[test]
fn borrows_the_exact_requested_row_and_preserves_signed_zero() {
    let mut storage = vec![0.0; FULL.end / size_of::<f32>()];
    for position in 0..3 {
        let first = active(position).start / size_of::<f32>();
        for (channel, value) in storage[first..first + VOCAB].iter_mut().enumerate() {
            *value = (position * VOCAB + channel) as f32;
        }
        storage[first + 7] = -0.0;
    }
    for position in 0..3 {
        let row = logits(bytes(&storage), active(position), FULL, position).unwrap();
        let first = active(position).start / size_of::<f32>();
        assert!(std::ptr::eq(row.as_ptr(), storage[first..].as_ptr()));
        assert_eq!(row.len(), VOCAB);
        for (channel, &value) in row.iter().enumerate() {
            let expected = if channel == 7 {
                -0.0
            } else {
                (position * VOCAB + channel) as f32
            };
            assert_eq!(value.to_bits(), expected.to_bits());
        }
    }
}

#[test]
fn rejects_stale_wrong_length_and_out_of_bounds_views() {
    let storage = vec![0.0; FULL.end / size_of::<f32>()];
    let data = bytes(&storage);
    let row = active(1);
    for (found, full, position) in [
        (active(0), FULL, 1),
        (row.start..row.end - 4, FULL, 1),
        (0..usize::MAX, FULL, 1),
        (row.clone(), FULL.start..FULL.end - 4, 1),
        (row.clone(), FULL.start..FULL.end + 4, 1),
        (row.clone(), usize::MAX - 3 * ROW_BYTES..usize::MAX, 1),
        (
            row.clone(),
            Range {
                start: FULL.end,
                end: FULL.start,
            },
            1,
        ),
        (row.clone(), FULL, usize::MAX),
        (row, FULL, 3),
    ] {
        assert!(logits(data, found, full, position).is_err());
    }
    assert!(logits(&data[..data.len() - 1], active(0), FULL, 0).is_err());
}

#[cfg(target_endian = "little")]
#[test]
fn rejects_unaligned_backing_even_for_aligned_offsets() {
    let storage = vec![0.0; FULL.end / size_of::<f32>() + 1];
    let data = &bytes(&storage)[1..];
    let error = logits(data, active(1), FULL, 1).unwrap_err();
    assert_eq!(error.to_string(), "active logits are not aligned for F32");
}

#[cfg(target_endian = "little")]
#[test]
fn rejects_nonfinite_active_logits_and_allows_inactive_poison() {
    let mut storage = vec![0.0; FULL.end / size_of::<f32>()];
    let last = active(2).end / size_of::<f32>() - 1;
    for nonfinite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        storage[last] = nonfinite;
        assert!(logits(bytes(&storage), active(1), FULL, 1).is_ok());
        let error = logits(bytes(&storage), active(2), FULL, 2).unwrap_err();
        assert_eq!(
            error.to_string(),
            format!("nonfinite logits at position 2, channel {}", VOCAB - 1),
        );
    }
}

#[cfg(target_endian = "big")]
#[test]
fn rejects_borrow_on_a_big_endian_host() {
    let storage = vec![0.0; FULL.end / size_of::<f32>()];
    let error = logits(bytes(&storage), active(0), FULL, 0).unwrap_err();
    assert_eq!(
        error.to_string(),
        "borrowing logits requires a little-endian host"
    );
}
