//! Analytical sparse matrices and explicit single-position GQA.
//! Never consult the dispatch list, the packed bytes or the Metal operations.

use std::collections::BTreeMap;

fn norm(x: &[f64], width: usize, role: usize) -> Vec<f64> {
    x.chunks_exact(width)
        .flat_map(|row| {
            let rms = (row.iter().map(|v| v * v).sum::<f64>() / width as f64 + f64::from(1e-6_f32))
                .sqrt();
            row.iter()
                .enumerate()
                .map(move |(i, v)| v / rms * (1. + ((role + i) % 5) as f64 / 16.))
        })
        .collect()
}

fn projection(x: &[f64], rows: usize, role: usize) -> Vec<f64> {
    (0..rows)
        .map(|r| {
            let coefficient = (1 + (role + r) % 7) as f64 / 8.;
            x[(37 * role + 17 * r) % x.len()] * coefficient
        })
        .collect()
}

// Round the widened value through F32 to the binary16 lattice. All
// fixture values are far below binary16 overflow.
fn stored(value: f64) -> f64 {
    let x = value as f32;
    assert!(x.abs() < 16.);
    let exponent = ((x.abs().to_bits() >> 23) as i32 - 127).max(-14);
    let step = 2_f64.powi(exponent - 10);
    (f64::from(x) / step).round_ties_even() * step
}

pub fn expected() -> BTreeMap<&'static str, Vec<f64>> {
    let input: Vec<_> = (0..2048).map(|i| ((i % 31) as f64 - 15.) / 16.).collect();
    let a = norm(&input, 2048, 0);
    let q = norm(&projection(&a, 2048, 1), 128, 4);
    let k = norm(&projection(&a, 1024, 2), 128, 5);
    let keys = k.iter().copied().map(stored).collect();
    let v = projection(&a, 1024, 3);
    let values: Vec<_> = v.iter().copied().map(stored).collect();
    // Position zero is the identity rotation. With one visible key each
    // query's softmax has exactly one weight of 1.
    let attention: Vec<_> = (0..2048)
        .map(|i| values[(i / 256) * 128 + i % 128])
        .collect();
    let after: Vec<_> = input
        .iter()
        .zip(projection(&attention, 2048, 8))
        .map(|(a, b)| a + b)
        .collect();
    let f = norm(&after, 2048, 10);
    let post: Vec<_> = projection(&f, 6144, 11)
        .into_iter()
        .zip(projection(&f, 6144, 12))
        .map(|(gate, up)| gate * up / (1. + (-gate).exp()))
        .collect();
    let residual = after
        .iter()
        .zip(projection(&post, 2048, 14))
        .map(|(a, b)| a + b)
        .collect();
    BTreeMap::from([
        ("q_norm", q.clone()),
        ("q_rope", q),
        ("k_norm", k),
        ("v", v),
        ("k_cache_f16", keys),
        ("v_cache_f16", values),
        ("attention", attention),
        ("after_attention", after),
        ("post_swiglu", post),
        ("residual", residual),
    ])
}
