use std::io;

use super::{PackedType, PackedView, invalid};

impl PackedView<'_> {
    /// Decode one little-endian row into exactly K caller-owned F32 values.
    /// An invalid index or destination length leaves the destination untouched.
    pub fn decode_row_f32(&self, index: u32, output: &mut [f32]) -> io::Result<()> {
        let row = self
            .row(index)
            .ok_or_else(|| invalid("packed row index out of bounds"))?;
        if output.len() != self.k() as usize {
            return Err(invalid("packed row destination must have exactly K values"));
        }
        match self.encoding() {
            PackedType::F32 => {
                for (bytes, value) in row.as_chunks::<4>().0.iter().zip(output) {
                    *value = f32::from_le_bytes(*bytes);
                }
            }
            PackedType::Q4K => {
                for (block, values) in row
                    .as_chunks::<144>()
                    .0
                    .iter()
                    .zip(output.as_chunks_mut::<256>().0)
                {
                    q4k(block, values);
                }
            }
            PackedType::Q6K => {
                for (block, values) in row
                    .as_chunks::<210>()
                    .0
                    .iter()
                    .zip(output.as_chunks_mut::<256>().0)
                {
                    q6k(block, values);
                }
            }
        }
        Ok(())
    }
}

fn f16_le(low: u8, high: u8) -> f32 {
    let bits = u32::from(u16::from_le_bytes([low, high]));
    let sign = (bits & 0x8000) << 16;
    let exponent = (bits >> 10) & 31;
    let fraction = bits & 1023;
    let magnitude = match exponent {
        0 => (fraction as f32 * (1.0 / 16_777_216.0)).to_bits(),
        31 => 0x7f80_0000 | (fraction << 13),
        _ => ((exponent + 112) << 23) | (fraction << 13),
    };
    f32::from_bits(sign | magnitude)
}

fn q4k(block: &[u8; 144], output: &mut [f32; 256]) {
    let scale = f16_le(block[0], block[1]);
    let minimum = f16_le(block[2], block[3]);
    let coefficients = &block[4..16];
    let codes = &block[16..];
    for (group, values) in output.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        // Groups 4–7 share the high two bits of groups 0–3's coefficient bytes.
        let (s, m) = if group < 4 {
            (coefficients[group] & 63, coefficients[group + 4] & 63)
        } else {
            let nibbles = coefficients[group + 4];
            (
                (nibbles & 15) | ((coefficients[group - 4] >> 6) << 4),
                (nibbles >> 4) | ((coefficients[group] >> 6) << 4),
            )
        };
        let s = scale * f32::from(s);
        let m = minimum * f32::from(m);
        let start = (group / 2) * 32;
        let shift = (group % 2) * 4;
        for (value, code) in values.iter_mut().zip(&codes[start..start + 32]) {
            *value = s * f32::from((code >> shift) & 15) - m;
        }
    }
}

fn q6k(block: &[u8; 210], output: &mut [f32; 256]) {
    let delta = f16_le(block[208], block[209]);
    for (index, value) in output.iter_mut().enumerate() {
        // Each half-block interleaves four 32-value groups across the bit planes.
        let half = index / 128;
        let group = (index % 128) / 32;
        let lane = index % 32;
        let low_byte = block[half * 64 + (group % 2) * 32 + lane];
        let high_byte = block[128 + half * 32 + lane];
        let low = (low_byte >> (4 * (group / 2))) & 15;
        let high = (high_byte >> (2 * group)) & 3;
        let code = i16::from(low | (high << 4)) - 32;
        let scale = i8::from_ne_bytes([block[192 + index / 16]]);
        *value = delta * f32::from(scale) * f32::from(code);
    }
}
