//! Borrow one completed position's raw logits from the three-position arena.
use std::{io, ops::Range};

const POSITIONS: usize = 3;
const VOCAB: usize = 151_936;
const ROW_BYTES: usize = VOCAB * size_of::<f32>();

/// Read exactly the position's aligned F32 row in the little-endian arena.
/// The caller supplies the planned logits allocation and completed arena bytes.
pub fn logits(
    data: &[u8],
    active: Range<usize>,
    full: Range<usize>,
    position: usize,
) -> io::Result<&[f32]> {
    if position >= POSITIONS {
        return Err(invalid(
            "logits position is outside the three-position arena",
        ));
    }
    if data.get(full.clone()).is_none() || full.len() != POSITIONS * ROW_BYTES {
        return Err(invalid("expected an in-bounds three-row logits allocation"));
    }
    let start = full.start + position * ROW_BYTES;
    if active != (start..start + ROW_BYTES) {
        return Err(invalid("active logits span does not match the position"));
    }
    if cfg!(target_endian = "big") {
        return Err(invalid("borrowing logits requires a little-endian host"));
    }

    // SAFETY: Every F32 bit pattern is valid. align_to returns only an aligned,
    // initialized middle slice within the same allocation, borrowed from data.
    let (prefix, row, suffix) = unsafe { data[active].align_to::<f32>() };
    if !prefix.is_empty() || !suffix.is_empty() || row.len() != VOCAB {
        return Err(invalid("active logits are not aligned for F32"));
    }
    if let Some(channel) = row.iter().position(|value| !value.is_finite()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("nonfinite logits at position {position}, channel {channel}"),
        ));
    }
    Ok(row)
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
