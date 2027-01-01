//! T01 scalar oracle for row-major signed weights with one binary16 scale per group.
//! Each group stores low-first two-bit codes followed by its little-endian scale.
//! The caller supplies the shape and scale bits. No model loading or scale fitting.

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    InvalidShape,
    SizeOverflow,
    WrongLength,
    InvalidScale,
    InvalidCode,
    NonzeroPadding,
    NonFinite,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidShape => "expected nonempty rows and columns and group width 64 or 128",
            Self::SizeOverflow => "ternary matrix size exceeds addressable storage",
            Self::WrongLength => "input length does not match ternary layout",
            Self::InvalidScale => "expected a finite nonnegative binary16 scale",
            Self::InvalidCode => "expected a signed ternary code",
            Self::NonzeroPadding => "ternary row padding must contain zero codes",
            Self::NonFinite => "non-finite input or dot product",
        })
    }
}

impl std::error::Error for Error {}

/// Sizes refer to the serialized payload only. Padded slots consume two bits each.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ledger {
    pub groups_per_row: usize,
    pub row_bytes: usize,
    pub padded_slots: usize,
    pub code_bytes: usize,
    pub scale_bytes: usize,
    pub total_bytes: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct Layout {
    rows: usize,
    columns: usize,
    width: usize,
    ledger: Ledger,
}

impl Layout {
    pub fn new(rows: usize, columns: usize, width: usize) -> Result<Self, Error> {
        if rows == 0 || columns == 0 || !matches!(width, 64 | 128) {
            return Err(Error::InvalidShape);
        }
        let groups_per_row = columns.div_ceil(width);
        let groups = rows
            .checked_mul(groups_per_row)
            .ok_or(Error::SizeOverflow)?;
        let slots = groups.checked_mul(width).ok_or(Error::SizeOverflow)?;
        // Even the expanded f32 control matrix must fit a Rust slice.
        if slots > isize::MAX as usize / size_of::<f32>() {
            return Err(Error::SizeOverflow);
        }
        let code_bytes = slots / 4;
        let scale_bytes = groups * 2;
        Ok(Self {
            rows,
            columns,
            width,
            ledger: Ledger {
                groups_per_row,
                row_bytes: groups_per_row * (width / 4 + 2),
                padded_slots: slots - rows * columns,
                code_bytes,
                scale_bytes,
                total_bytes: code_bytes + scale_bytes,
            },
        })
    }

    pub fn ledger(self) -> Ledger {
        self.ledger
    }

    /// Pack exactly rows × columns signs and one binary16 bit pattern per group.
    /// The final group in each row is zero-filled before the next row starts.
    pub fn pack(self, signs: &[i8], scales: &[u16]) -> Result<Vec<u8>, Error> {
        if signs.len() != self.rows * self.columns || scales.len() != self.ledger.scale_bytes / 2 {
            return Err(Error::WrongLength);
        }
        let mut packed = Vec::with_capacity(self.ledger.total_bytes);
        let blocks = signs
            .chunks_exact(self.columns)
            .flat_map(|r| r.chunks(self.width));
        for (block, &bits) in blocks.zip(scales) {
            scale(bits)?;
            let start = packed.len();
            packed.resize(start + self.width / 4, 0);
            for (i, sign) in block.iter().enumerate() {
                let code: u8 = match sign {
                    0 => 0,
                    1 => 1,
                    -1 => 2,
                    _ => return Err(Error::InvalidCode),
                };
                packed[start + i / 4] |= code << (2 * (i % 4));
            }
            packed.extend_from_slice(&bits.to_le_bytes());
        }
        Ok(packed)
    }

    /// Read all codes including row tails, returning only logical signs and raw scales.
    pub fn unpack(self, bytes: &[u8]) -> Result<(Vec<i8>, Vec<u16>), Error> {
        if bytes.len() != self.ledger.total_bytes {
            return Err(Error::WrongLength);
        }
        let mut signs = Vec::with_capacity(self.rows * self.columns);
        let mut scales = Vec::with_capacity(self.ledger.scale_bytes / 2);
        for row in bytes.chunks_exact(self.ledger.row_bytes) {
            let mut column = 0;
            for group in row.chunks_exact(self.width / 4 + 2) {
                let (codes, raw) = group.split_at(self.width / 4);
                let bits = u16::from_le_bytes([raw[0], raw[1]]);
                scale(bits)?;
                scales.push(bits);
                for &byte in codes {
                    for shift in [0, 2, 4, 6] {
                        let sign = match (byte >> shift) & 3 {
                            0 => 0,
                            1 => 1,
                            2 => -1,
                            _ => return Err(Error::InvalidCode),
                        };
                        if column < self.columns {
                            signs.push(sign);
                        } else if sign != 0 {
                            return Err(Error::NonzeroPadding);
                        }
                        column += 1;
                    }
                }
            }
        }
        Ok((signs, scales))
    }

    /// Deliberately expand signs before multiplying. Input activations are binary16
    /// bit patterns. Accumulate in ascending logical column order in binary32.
    pub fn matvec(self, bytes: &[u8], activations: &[u16]) -> Result<Vec<f32>, Error> {
        if activations.len() != self.columns {
            return Err(Error::WrongLength);
        }
        let (signs, scales) = self.unpack(bytes)?;
        let input = activations
            .iter()
            .copied()
            .map(half)
            .collect::<Result<Vec<_>, _>>()?;
        let mut output = Vec::with_capacity(self.rows);
        let mut group_scales = scales.into_iter();
        for row in signs.chunks_exact(self.columns) {
            let mut sum = 0.0;
            for (block, x) in row.chunks(self.width).zip(input.chunks(self.width)) {
                let s = scale(group_scales.next().ok_or(Error::WrongLength)?)?;
                for (&q, &a) in block.iter().zip(x) {
                    sum += f32::from(q) * s * a;
                }
            }
            if !sum.is_finite() {
                return Err(Error::NonFinite);
            }
            output.push(sum);
        }
        Ok(output)
    }
}

/// Nearest signed level at a fixed stored scale, ties toward zero.
/// A zero scale collapses all three levels to zero.
pub fn quantize(value: f32, scale_bits: u16) -> Result<i8, Error> {
    if !value.is_finite() {
        return Err(Error::NonFinite);
    }
    let s = scale(scale_bits)?;
    Ok(if s == 0.0 || value.abs() <= 0.5 * s {
        0
    } else if value > 0.0 {
        1
    } else {
        -1
    })
}

fn scale(bits: u16) -> Result<f32, Error> {
    half(bits)
        .ok()
        .filter(|s| *s >= 0.0)
        .ok_or(Error::InvalidScale)
}

// All finite binary16 values, including subnormals, are exact in binary32.
fn half(bits: u16) -> Result<f32, Error> {
    let exponent = i32::from((bits >> 10) & 31);
    let fraction = f32::from(bits & 1023);
    let magnitude = match exponent {
        31 => return Err(Error::NonFinite),
        0 => fraction * 2.0_f32.powi(-24),
        _ => (1024.0 + fraction) * 2.0_f32.powi(exponent - 25),
    };
    Ok(if bits & 0x8000 == 0 {
        magnitude
    } else {
        -magnitude
    })
}
