const K_BLOCK: usize = 256;

#[derive(Clone, Copy)]
pub(super) enum DType {
    F32,
    Q4K,
    Q6K,
}

impl DType {
    pub(super) fn from_name(name: &str) -> Option<Self> {
        match name {
            "F32" => Some(Self::F32),
            "Q4_K" => Some(Self::Q4K),
            "Q6_K" => Some(Self::Q6K),
            _ => None,
        }
    }

    pub(super) fn decode(self, bytes: &[u8], count: usize) -> Vec<f64> {
        let mut values = Vec::with_capacity(count);
        match self {
            Self::F32 => values.extend(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&bytes| f64::from(f32::from_le_bytes(bytes))),
            ),
            Self::Q4K => {
                for block in bytes.as_chunks::<144>().0 {
                    decode_q4k(block, &mut values);
                }
            }
            Self::Q6K => {
                for block in bytes.as_chunks::<210>().0 {
                    decode_q6k(block, &mut values);
                }
            }
        }
        values
    }
}

pub(super) fn half(bytes: [u8; 2]) -> f32 {
    let bits = u32::from(u16::from_le_bytes(bytes));
    let mantissa = bits & 0x03ff;
    let sign = (bits & 0x8000) << 16;
    match (bits >> 10) & 0x1f {
        0 => f32::from_bits(sign | ((mantissa as f32) * (1.0 / 16_777_216.0)).to_bits()),
        31 => f32::from_bits(sign | 0x7f80_0000 | (mantissa << 13)),
        exponent => f32::from_bits(sign | ((exponent + 112) << 23) | (mantissa << 13)),
    }
}

// GGML Q4_K stores eight affine 32-wide groups. The first four scale
// and minimum pairs carry six bits directly. Their spare bits combine
// with the following four bytes to form the last four pairs.
fn decode_q4k(block: &[u8; 144], values: &mut Vec<f64>) {
    let base = half([block[0], block[1]]);
    let base_min = half([block[2], block[3]]);
    let packed_scales = &block[4..16];
    for group in 0..8 {
        let (scale, min) = if group < 4 {
            (packed_scales[group] & 63, packed_scales[group + 4] & 63)
        } else {
            let low = packed_scales[group + 4];
            (
                (low & 15) | ((packed_scales[group - 4] >> 6) << 4),
                (low >> 4) | ((packed_scales[group] >> 6) << 4),
            )
        };
        let scale = base * f32::from(scale);
        let min = base_min * f32::from(min);
        let shift = 4 * (group % 2);
        let start = 16 + (group / 2) * 32;
        for &packed in &block[start..start + 32] {
            let quant = (packed >> shift) & 15;
            values.push(f64::from(scale * f32::from(quant) - min));
        }
    }
}

// GGML Q6_K has two 128-wide halves of split low/high planes. Every
// 16 values use a signed scale, and codes are centered by subtracting 32.
fn decode_q6k(block: &[u8; 210], values: &mut Vec<f64>) {
    let base = half([block[208], block[209]]);
    for index in 0..K_BLOCK {
        let half = index / 128;
        let group = index % 128 / 32;
        let lane = index % 32;
        let low = (block[half * 64 + group % 2 * 32 + lane] >> (4 * (group / 2))) & 15;
        let high = (block[128 + half * 32 + lane] >> (2 * group)) & 3;
        let quant = i16::from((high << 4) | low) - 32;
        let scale = f32::from(block[192 + index / 16] as i8);
        values.push(f64::from(base * scale * f32::from(quant)));
    }
}
