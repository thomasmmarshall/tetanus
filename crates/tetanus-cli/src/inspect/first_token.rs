//! F32 operators for the first token, when every query sees exactly one key.

type OpResult<T> = Result<T, &'static str>;

fn check_finite(values: &[f32]) -> OpResult<()> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err("non-finite first-token value");
    }
    Ok(())
}

/// Normalize each head independently using one learned gain vector.
pub(super) fn rms_norm(input: &[f32], gain: &[f32], epsilon: f32) -> OpResult<Vec<f32>> {
    if input.is_empty() || gain.is_empty() || !input.len().is_multiple_of(gain.len()) {
        return Err("RMSNorm requires complete nonempty heads");
    }
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err("RMSNorm requires finite positive epsilon");
    }
    check_finite(input)?;
    check_finite(gain)?;

    let mut output = Vec::with_capacity(input.len());
    let root_epsilon = epsilon.sqrt();
    for head in input.chunks_exact(gain.len()) {
        // Scaling before squaring keeps large finite heads in range.
        let scale = head
            .iter()
            .map(|value| value.abs())
            .fold(root_epsilon, f32::max);
        let mean_square = head
            .iter()
            .map(|value| (value / scale).powi(2))
            .sum::<f32>()
            / head.len() as f32;
        let denominator = (mean_square + (root_epsilon / scale).powi(2)).sqrt();
        output.extend(head.iter().zip(gain).map(|(&value, &weight)| {
            let scaled = value / scale;
            let normalized = scaled / denominator;
            // A learned gain can restore a tiny nonzero lane to F32 range.
            if value != 0.0
                && (scaled.abs() < f32::MIN_POSITIVE || normalized.abs() < f32::MIN_POSITIVE)
            {
                (f64::from(value) / f64::from(scale) / f64::from(denominator) * f64::from(weight))
                    as f32
            } else {
                normalized * weight
            }
        }));
    }
    check_finite(&output)?;
    Ok(output)
}

/// Position zero has zero angles, so its RoPE output is the normalized Q/K.
pub(super) fn normalize_qk(
    query: &[f32],
    key: &[f32],
    query_gain: &[f32],
    key_gain: &[f32],
    epsilon: f32,
) -> OpResult<(Vec<f32>, Vec<f32>)> {
    if query_gain.len() != key_gain.len() || !query_gain.len().is_multiple_of(2) {
        return Err("Q/K RoPE requires equal even head widths");
    }
    Ok((
        rms_norm(query, query_gain, epsilon)?,
        rms_norm(key, key_gain, epsilon)?,
    ))
}

/// Encode a finite F32 cache value using binary16 round-to-nearest, ties-even.
pub(super) fn encode_cache_value(value: f32) -> OpResult<u16> {
    if !value.is_finite() {
        return Err("non-finite F32 cache value");
    }
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = (bits >> 23) & 255;
    let fraction = bits & 0x007f_ffff;
    let (base, mantissa, discarded) = match exponent {
        0..=101 => return Ok(sign),
        102..=112 => (0, fraction | 0x0080_0000, 126 - exponent),
        113..=142 => ((exponent - 112) << 10, fraction, 13),
        _ => return Err("F16 cache value overflow"),
    };
    let kept = mantissa >> discarded;
    let remainder = mantissa & ((1 << discarded) - 1);
    let midpoint = 1 << (discarded - 1);
    let increment = u32::from(remainder > midpoint || (remainder == midpoint && kept & 1 != 0));
    let magnitude = base + kept + increment;
    if magnitude >= 0x7c00 {
        return Err("F16 cache value overflow");
    }
    Ok(sign | magnitude as u16)
}

pub(super) fn decode_value(bits: u16) -> OpResult<f32> {
    let exponent = i32::from((bits >> 10) & 31);
    let fraction = f32::from(bits & 1023);
    let value = match exponent {
        0 => fraction * 2.0_f32.powi(-24),
        31 => return Err("non-finite F16 cache value"),
        _ => (1024.0 + fraction) * 2.0_f32.powi(exponent - 25),
    };
    Ok(if bits & 0x8000 == 0 { value } else { -value })
}

/// With one visible value the softmax is one. Each contiguous group of
/// query heads receives its associated stored F16 value head, widened to F32.
pub(super) fn attend(
    values: &[u16],
    query_heads: usize,
    kv_heads: usize,
    head_width: usize,
) -> OpResult<Vec<f32>> {
    if kv_heads == 0
        || query_heads == 0
        || !query_heads.is_multiple_of(kv_heads)
        || head_width == 0
        || kv_heads.checked_mul(head_width) != Some(values.len())
    {
        return Err("invalid first-token GQA dimensions");
    }
    let width = query_heads
        .checked_mul(head_width)
        .ok_or("first-token GQA width overflow")?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(width)
        .map_err(|_| "first-token GQA output is too large")?;
    let groups = query_heads / kv_heads;
    for head in values.chunks_exact(head_width) {
        let value = head
            .iter()
            .map(|&bits| decode_value(bits))
            .collect::<OpResult<Vec<_>>>()?;
        for _ in 0..groups {
            output.extend_from_slice(&value);
        }
    }
    Ok(output)
}

pub(super) fn add_residual(state: &[f32], update: &[f32]) -> OpResult<Vec<f32>> {
    if state.is_empty() || state.len() != update.len() {
        return Err("residual vectors must have the same nonzero width");
    }
    check_finite(state)?;
    check_finite(update)?;
    let output: Vec<_> = state
        .iter()
        .zip(update)
        .map(|(state, update)| state + update)
        .collect();
    check_finite(&output)?;
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qk_position_zero_preserves_independently_normalized_heads() {
        let (query, key) = normalize_qk(
            &[3.0, 4.0, 0.0, 0.0],
            &[1.0, -1.0],
            &[2.0, -0.5],
            &[1.0, 3.0],
            0.5,
        )
        .unwrap();
        let q_rms = 13.0_f64.sqrt();
        let k_rms = 1.5_f64.sqrt();
        let expected = [
            6.0 / q_rms,
            -2.0 / q_rms,
            0.0,
            0.0,
            1.0 / k_rms,
            -3.0 / k_rms,
        ];
        for (actual, reference) in query.into_iter().chain(key).zip(expected) {
            assert!((f64::from(actual) - reference).abs() < 3e-7);
        }
        assert_eq!(
            rms_norm(&[f32::MAX, f32::MAX], &[1.0, 1.0], 1e-6),
            Ok(vec![1.0, 1.0])
        );
    }

    #[test]
    fn learned_gain_preserves_signed_tiny_lanes_in_large_heads() {
        for (large, small) in [(f32::MAX, f32::MIN_POSITIVE), (1e30, 1e-30)] {
            for value in [small, -small] {
                let actual = rms_norm(&[large, value], &[1.0, large], 1e-6).unwrap();
                let expected = f64::from(value) * 2.0_f64.sqrt();
                assert!(
                    (f64::from(actual[1]) / expected - 1.0).abs() < 2e-7,
                    "{actual:?}"
                );
                assert_eq!(actual[1].is_sign_negative(), value.is_sign_negative());
            }
        }
    }

    #[test]
    fn one_value_is_repeated_in_contiguous_groups_with_f16_rounding() {
        // 0x3c01 stores exactly 1 + 1/1024, e.g. after rounding 1.001 to F16.
        let a = 1.0 + 1.0 / 1024.0;
        let tiny = 2.0_f32.powi(-24);
        let output = attend(&[0x3c01, 0x8000, 0xc000, 0x0001], 4, 2, 2).unwrap();
        assert_eq!(output, [a, -0.0, a, -0.0, -2.0, tiny, -2.0, tiny]);
        assert_eq!(output[1].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(
            add_residual(&output, &[1.0; 8]).unwrap(),
            [a + 1.0, 1.0, a + 1.0, 1.0, -1.0, 1.0, -1.0, 1.0]
        );
    }

    #[test]
    fn cache_encoding_rounds_ties_even_and_guards_binary16_boundaries() {
        for bits in 0_u16..=u16::MAX {
            if let Ok(value) = decode_value(bits) {
                assert_eq!(encode_cache_value(value), Ok(bits));
            }
        }
        assert_eq!(encode_cache_value(1.001), Ok(0x3c01));
        assert_eq!(encode_cache_value(1.0 + 2.0_f32.powi(-11)), Ok(0x3c00));
        assert_eq!(
            encode_cache_value(1.0 + 3.0 * 2.0_f32.powi(-11)),
            Ok(0x3c02)
        );
        assert_eq!(encode_cache_value(-2.0_f32.powi(-25)), Ok(0x8000));
        assert_eq!(encode_cache_value(3.0 * 2.0_f32.powi(-25)), Ok(2));
        assert_eq!(encode_cache_value(65_519.0), Ok(0x7bff));
        assert!(encode_cache_value(65_520.0).is_err());
        assert!(encode_cache_value(f32::NAN).is_err());
    }

    #[test]
    fn rejects_malformed_shapes_nonfinite_inputs_and_overflowed_results() {
        assert!(normalize_qk(&[1.0; 3], &[1.0; 3], &[1.0; 3], &[1.0; 3], 1e-6).is_err());
        assert!(rms_norm(&[1.0], &[], 1e-6).is_err());
        assert!(rms_norm(&[1.0], &[1.0], 0.0).is_err());
        assert!(rms_norm(&[1.0], &[f32::INFINITY], 1e-6).is_err());
        assert!(attend(&[0x3c00; 4], 3, 2, 2).is_err());
        assert!(attend(&[0x3c00; 4], usize::MAX - 1, 2, 2).is_err());
        assert!(attend(&[0x7c00, 0x7e00], 2, 1, 2).is_err());
        assert!(add_residual(&[1.0], &[]).is_err());
        assert!(add_residual(&[f32::NAN], &[0.0]).is_err());
        assert!(add_residual(&[f32::MAX], &[f32::MAX]).is_err());
    }
}
