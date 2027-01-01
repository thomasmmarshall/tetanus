//! Independent scalar comparison for the compact F32 rotated K tap.

use super::{
    block::{D, KV},
    sequence::SequencePlan,
};
use crate::block_cache::check_value_cache;

#[path = "metal_error.rs"]
pub mod metal_error;

/// Evaluate split-half Qwen3 RoPE in F64 over the F32 pre-RoPE K tap.
pub fn reference_rotation(keys: &[f32], plan: SequencePlan) -> Vec<f64> {
    assert_eq!(keys.len(), plan.positions().len() * KV);
    let mut reference = vec![0.0; keys.len()];
    for ((position, input), output) in plan
        .positions()
        .zip(keys.as_chunks::<KV>().0)
        .zip(reference.as_chunks_mut::<KV>().0)
    {
        for (head, result) in input
            .as_chunks::<D>()
            .0
            .iter()
            .zip(output.as_chunks_mut::<D>().0)
        {
            for i in 0..D / 2 {
                let (sin, cos) =
                    (position as f64 * 10.0_f64.powf(-12.0 * i as f64 / D as f64)).sin_cos();
                let x = f64::from(head[i]);
                let y = f64::from(head[i + D / 2]);
                result[i] = x * cos - y * sin;
                result[i + D / 2] = y * cos + x * sin;
            }
        }
    }
    reference
}

/// Reuse the independent same-source F32-to-F16 check on each current row.
pub fn check_same_source(plan: SequencePlan, key: &[u8], cache: &[u8]) -> Result<(), String> {
    if key.len() != plan.rope().kv_input_bytes() || cache.len() != plan.rope().cache_bytes() {
        return Err("wrong F32 key tap or F16 cache length".into());
    }
    for (position, actual) in plan.positions().zip(key.as_chunks::<{ KV * 4 }>().0) {
        let stored = &cache.as_chunks::<{ KV * 2 }>().0[position];
        check_value_cache(|name| match name {
            "v" => Some(actual.as_slice()),
            "v_cache_f16" => Some(stored.as_slice()),
            _ => None,
        })
        .map_err(|error| format!("key cache position {position}: {error:?}"))?;
    }
    Ok(())
}
