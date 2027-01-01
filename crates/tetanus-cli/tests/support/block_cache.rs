//! Portable views over one position-zero block's completed tap bytes.

use std::collections::BTreeMap;

const KV: usize = 8 * 128;

#[derive(Debug, PartialEq, Eq)]
pub enum TapError {
    Missing(&'static str),
    Length {
        name: &'static str,
        expected_bytes: usize,
        actual_bytes: usize,
    },
    NonFinite {
        name: &'static str,
        index: usize,
    },
    KeyRounding {
        index: usize,
        source_bits: u32,
        stored_bits: u16,
    },
    ValueRounding {
        index: usize,
        source_bits: u32,
        stored_bits: u16,
    },
}

/// Flatten token/head/channel order using exact little-endian widening. The
/// position-zero k_rope tap uses the F32 k_norm bytes because RoPE is the
/// identity here. The key cache remains a separate post-rounding tap.
pub fn extract_position_zero<'a>(
    lookup: impl Fn(&str) -> Option<&'a [u8]>,
) -> Result<BTreeMap<&'static str, Vec<f32>>, TapError> {
    let mut taps = BTreeMap::new();
    for (name, count) in [
        ("q_norm", 2048),
        ("k_norm", KV),
        ("q_rope", 2048),
        ("v", KV),
        ("attention", 2048),
        ("after_attention", 2048),
        ("post_swiglu", 6144),
        ("residual", 2048),
    ] {
        let source = bytes(&lookup, name, count * 4)?;
        taps.insert(
            name,
            source
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .enumerate()
                .map(|(i, raw)| finite(name, i, f32::from_le_bytes(raw)))
                .collect::<Result<Vec<_>, _>>()?,
        );
    }
    for name in ["k_cache_f16", "v_cache_f16"] {
        let source = bytes(&lookup, name, KV * 2)?;
        taps.insert(
            name,
            source
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .enumerate()
                .map(|(i, raw)| finite(name, i, widen_half(u16::from_le_bytes(raw))))
                .collect::<Result<Vec<_>, _>>()?,
        );
    }
    taps.insert("k_rope", taps["k_norm"].clone());
    Ok(taps)
}

/// Check the stored cache against the exact value obtained by converting
/// the same execution's F32 V tap to binary16, including the sign of zero.
pub fn check_value_cache<'a>(lookup: impl Fn(&str) -> Option<&'a [u8]>) -> Result<(), TapError> {
    check_cache(lookup, Cache::Value)
}

/// At position zero K rotation is the identity. Compare rounded K with the
/// key cache, allowing either sign of zero.
pub fn check_key_cache<'a>(lookup: impl Fn(&str) -> Option<&'a [u8]>) -> Result<(), TapError> {
    check_cache(lookup, Cache::Key)
}

#[derive(Clone, Copy)]
enum Cache {
    Key,
    Value,
}

fn check_cache<'a>(
    lookup: impl Fn(&str) -> Option<&'a [u8]>,
    cache: Cache,
) -> Result<(), TapError> {
    let (source_name, cache_name) = match cache {
        Cache::Key => ("k_norm", "k_cache_f16"),
        Cache::Value => ("v", "v_cache_f16"),
    };
    let source = bytes(&lookup, source_name, KV * 4)?;
    let stored = bytes(&lookup, cache_name, KV * 2)?;
    for (index, (&value, &half)) in source
        .as_chunks::<4>()
        .0
        .iter()
        .zip(stored.as_chunks::<2>().0)
        .enumerate()
    {
        let value = finite(source_name, index, f32::from_le_bytes(value))?;
        let stored_bits = u16::from_le_bytes(half);
        let widened = finite(cache_name, index, widen_half(stored_bits))?;
        let rounded = round_to_half_lattice(value);
        match cache {
            Cache::Key if rounded != widened => {
                return Err(TapError::KeyRounding {
                    index,
                    source_bits: value.to_bits(),
                    stored_bits,
                });
            }
            Cache::Value if rounded.to_bits() != widened.to_bits() => {
                return Err(TapError::ValueRounding {
                    index,
                    source_bits: value.to_bits(),
                    stored_bits,
                });
            }
            _ => {}
        }
    }
    Ok(())
}

fn bytes<'a>(
    lookup: &impl Fn(&str) -> Option<&'a [u8]>,
    name: &'static str,
    expected_bytes: usize,
) -> Result<&'a [u8], TapError> {
    let data = lookup(name).ok_or(TapError::Missing(name))?;
    if data.len() != expected_bytes {
        return Err(TapError::Length {
            name,
            expected_bytes,
            actual_bytes: data.len(),
        });
    }
    Ok(data)
}

fn finite(name: &'static str, index: usize, value: f32) -> Result<f32, TapError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(TapError::NonFinite { name, index })
    }
}

fn widen_half(bits: u16) -> f32 {
    let fraction = f32::from(bits & 1023) / 1024.0;
    let magnitude = match (bits >> 10) & 31 {
        0 => fraction * 2_f32.powi(-14),
        31 if fraction == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        exponent => (1.0 + fraction) * 2_f32.powi(i32::from(exponent) - 15),
    };
    if bits & 0x8000 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

// Quantize on the binary16 lattice in F64. A power-of-two step keeps this
// calculation exact for F32 sources, including midpoint and subnormal cases.
fn round_to_half_lattice(value: f32) -> f32 {
    if value.abs() >= 65_520.0 {
        return f32::INFINITY.copysign(value);
    }
    let exponent = ((value.abs().to_bits() >> 23) as i32 - 127).max(-14);
    let step = 2_f64.powi(exponent - 10);
    ((f64::from(value) / step).round_ties_even() * step) as f32
}
