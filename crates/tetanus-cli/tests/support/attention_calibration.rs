//! Synthetic attention fixtures and independent explicit-score oracle.

use super::AttentionShape;

pub(super) fn exact_half(value: f64) -> u16 {
    match value {
        -2.0 => 0xc000,
        -1.0 => 0xbc00,
        -0.5 => 0xb800,
        -0.25 => 0xb400,
        0.0 => 0,
        0.25 => 0x3400,
        0.5 => 0x3800,
        1.0 => 0x3c00,
        2.0 => 0x4000,
        16.0 => 0x4c00,
        _ => panic!("fixture value lacks a literal half encoding"),
    }
}

pub(super) fn input_fingerprint(shape: AttentionShape, q: &[f32], k: &[u16], v: &[u16]) -> u64 {
    let shape_bytes = [
        shape.query_tokens,
        shape.kv_tokens,
        shape.query_start,
        shape.query_heads,
        shape.kv_heads,
        shape.head_dim,
    ]
    .into_iter()
    .flat_map(u32::to_le_bytes);
    let q_bytes = q.iter().flat_map(|value| value.to_le_bytes());
    let kv_bytes = k.iter().chain(v).flat_map(|value| value.to_le_bytes());
    shape_bytes
        .chain(q_bytes)
        .chain(kv_bytes)
        .fold(0xcbf29ce484222325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
        })
}

// Independent explicit matrix rows and two-pass normalization in f64.
fn reference(shape: AttentionShape, q: &[f32], keys: &[f64], values: &[f64]) -> Vec<f64> {
    let dim = shape.head_dim as usize;
    let q_heads = shape.query_heads as usize;
    let kv_heads = shape.kv_heads as usize;
    let mut output = Vec::with_capacity(q.len());
    for (query, query_heads) in q.chunks_exact(q_heads * dim).enumerate() {
        let visible = shape.query_start as usize + query + 1;
        for (head, q) in query_heads.chunks_exact(dim).enumerate() {
            let kv_head = head * kv_heads / q_heads;
            let keys = keys.chunks_exact(kv_heads * dim).take(visible);
            let scores: Vec<f64> = keys
                .map(|token| {
                    q.iter()
                        .zip(&token[kv_head * dim..][..dim])
                        .map(|(&q, &k)| f64::from(q) * k)
                        .sum::<f64>()
                        / (dim as f64).sqrt()
                })
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<_> = scores
                .into_iter()
                .map(|score| (score - max).exp())
                .collect();
            let sum: f64 = weights.iter().sum();
            for channel in 0..dim {
                output.push(
                    weights
                        .iter()
                        .zip(values.chunks_exact(kv_heads * dim))
                        .map(|(weight, token)| (weight / sum) * token[kv_head * dim + channel])
                        .sum(),
                );
            }
        }
    }
    output
}

pub(super) struct Case {
    pub label: &'static str,
    pub shape: AttentionShape,
    pub q: Vec<f32>,
    pub k: Vec<u16>,
    pub v: Vec<u16>,
}

impl Case {
    pub fn reference(&self) -> Vec<f64> {
        let k: Vec<_> = self.k.iter().copied().map(decode_fixture_half).collect();
        let v: Vec<_> = self.v.iter().copied().map(decode_fixture_half).collect();
        reference(self.shape, &self.q, &k, &v)
    }
}

fn decode_fixture_half(bits: u16) -> f64 {
    let magnitude = bits & 0x7fff;
    if magnitude == 0 {
        return 0.0;
    }
    let exponent = i32::from(magnitude >> 10);
    assert!(
        (1..31).contains(&exponent),
        "fixture expects normal half values"
    );
    let sign = if bits == magnitude { 1.0 } else { -1.0 };
    sign * f64::from(1024 + (magnitude & 1023)) * 2.0_f64.powi(exponent - 25)
}

#[cfg(target_os = "macos")]
pub(super) fn mixed_cases() -> impl Iterator<Item = Case> {
    let lut = [-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0];
    [1, 31, 32, 33, 128, 256].into_iter().map(move |dim| {
        let shape = AttentionShape {
            query_start: 125,
            query_tokens: 4,
            kv_tokens: 129,
            query_heads: 4,
            kv_heads: if dim == 31 { 4 } else { 2 },
            head_dim: dim,
        };
        let q = (0..16 * dim as usize)
            .map(|i| lut[(i * 5 + i / 7) % 9] as f32 * if i % 3 == 0 { 64.0 } else { 0.015625 })
            .collect();
        let kv_elements = (shape.kv_tokens * shape.kv_heads * dim) as usize;
        let k = (0..kv_elements)
            .map(|i| exact_half(lut[(i * 7 + i / 5 + 1) % 9]))
            .collect();
        let v = (0..kv_elements)
            .map(|i| exact_half(lut[(i * 4 + i / 11 + 2) % 9]))
            .collect();
        Case {
            label: "mixed",
            shape,
            q,
            k,
            v,
        }
    })
}

pub(super) fn near_zero_case() -> Case {
    let shape = AttentionShape {
        query_start: 4,
        query_tokens: 1,
        kv_tokens: 6,
        query_heads: 4,
        kv_heads: 2,
        head_dim: 33,
    };
    let stride = (shape.kv_heads * shape.head_dim) as usize;
    let mut state = 17_u32;
    let mut sign = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((state >> 16) as u16) & 0x8000
    };

    let q = (0..shape.query_heads * shape.head_dim)
        .map(|_| if sign() == 0 { 1.0 / 64.0 } else { -1.0 / 64.0 })
        .collect();
    let pair_a: Vec<_> = (0..stride).map(|_| exact_half(1.0) | sign()).collect();
    let pair_b: Vec<_> = (0..stride).map(|_| exact_half(2.0) | sign()).collect();
    let k = [
        pair_a.as_slice(),
        &pair_a,
        &pair_b,
        &pair_b,
        &vec![0; stride],
        &vec![0; stride],
    ]
    .concat();

    let positive: Vec<_> = (0..stride).map(|_| exact_half(1.0) | sign()).collect();
    let reduced_opposite: Vec<_> = positive.iter().map(|value| (value ^ 0x8000) - 1).collect();
    let large: Vec<_> = (0..stride).map(|_| exact_half(2.0) | sign()).collect();
    let opposite: Vec<_> = large.iter().map(|value| value ^ 0x8000).collect();
    let v = [
        positive.as_slice(),
        &reduced_opposite,
        &large,
        &opposite,
        &vec![0; stride],
        &vec![exact_half(16.0); stride],
    ]
    .concat();
    Case {
        label: "near-zero",
        shape,
        q,
        k,
        v,
    }
}

/// An oracle fixture guard. This bound is about the intended reference
/// magnitude, independent of the GPU's unchecked calibration errors.
pub(super) fn check_near_zero(expected: &[f64]) {
    assert_eq!(expected.len(), 4 * 33);
    for value in expected {
        assert!(
            (1.0 / 16384.0..1.0 / 4096.0).contains(&value.abs()),
            "{value}"
        );
    }
}

#[test]
fn paired_fixture_preserves_a_nonzero_residual_in_stored_halves() {
    let case = near_zero_case();
    let row = (case.shape.kv_heads * case.shape.head_dim) as usize;
    for channel in 0..row {
        assert_eq!(case.k[channel], case.k[row + channel]);
        assert_eq!(case.k[2 * row + channel], case.k[3 * row + channel]);
        let a = decode_fixture_half(case.v[channel]);
        let b = decode_fixture_half(case.v[row + channel]);
        assert_eq!(a + b, a.signum() / 2048.0);
        assert_eq!(
            case.v[2 * row + channel] ^ 0x8000,
            case.v[3 * row + channel]
        );
        assert_eq!(case.v[4 * row + channel], 0);
        assert_eq!(decode_fixture_half(case.v[5 * row + channel]), 16.0);
    }
    check_near_zero(&case.reference());
    assert_eq!(
        input_fingerprint(case.shape, &case.q, &case.k, &case.v),
        0x8c7f15760befa22d,
        "{} fixture changed",
        case.label,
    );
}
