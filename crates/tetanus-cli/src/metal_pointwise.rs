//! Contiguous token-major FP32 residual and feed-forward operations.

#[cfg(target_os = "macos")]
mod metal;
#[cfg(target_os = "macos")]
pub use crate::metal_decode::BufferBinding;
#[cfg(target_os = "macos")]
pub use metal::Pointwise;

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Operation {
    Residual,
    SwiGlu,
}

#[derive(Debug, Eq, PartialEq)]
pub enum Error {
    InvalidCount,
    Unaligned(usize),
    OutOfBounds(usize),
    Overlap(usize),
    DeviceMismatch,
    Pipeline(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Metal pointwise operation: {self:?}")
    }
}

impl std::error::Error for Error {}

/// Check (left, right, output) byte ranges. The two inputs are read-only.
/// Each tuple gives a resource identity, byte offset and full buffer length.
pub fn validate<T: Eq>(elements: usize, bindings: [(T, usize, usize); 3]) -> Result<(), Error> {
    if elements == 0 || u32::try_from(elements).is_err() {
        return Err(Error::InvalidCount);
    }
    let bytes = elements
        .checked_mul(size_of::<f32>())
        .ok_or(Error::InvalidCount)?;
    let mut ends = [0; 3];
    for (i, (_, offset, length)) in bindings.iter().enumerate() {
        if !offset.is_multiple_of(align_of::<f32>()) {
            return Err(Error::Unaligned(i));
        }
        ends[i] = offset
            .checked_add(bytes)
            .filter(|end| end <= length)
            .ok_or(Error::OutOfBounds(i))?;
    }
    for i in 0..2 {
        if bindings[i].0 == bindings[2].0 && bindings[i].1 < ends[2] && bindings[2].1 < ends[i] {
            return Err(Error::Overlap(i));
        }
    }
    Ok(())
}
