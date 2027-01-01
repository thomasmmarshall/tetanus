//! Byte extents for the activation bindings of one fixed Qwen3 layer.

use std::collections::BTreeMap;

use super::{
    block::{FF, H, STEPS, Step},
    sequence::SequencePlan,
};

/// Input and output byte extents for the active chunk and its full KV caches.
/// Weights and learned normalization gains are supplied by the caller's
/// immutable layer bindings. The optional rotated key tap is compact F32.
pub fn spans(plan: SequencePlan, trace_key: bool) -> BTreeMap<&'static str, usize> {
    let tokens = plan.positions().len();
    let active = |elements| tokens * elements * size_of::<f32>();
    let mut schema = BTreeMap::from([("input", active(H))]);

    for step in STEPS {
        match step {
            Step::Norm(_, _, output, rows, width) => {
                schema.insert(output, active(rows * width));
            }
            Step::Project(_, _, output, rows, _) => {
                schema.insert(output, active(rows));
            }
            Step::Rope => {
                let rope = plan.rope();
                schema.insert("q_rope", rope.query_bytes());
                schema.insert("k_cache_f16", rope.cache_bytes());
                schema.insert("v_cache_f16", rope.cache_bytes());
                if trace_key {
                    schema.insert("k_rope", rope.kv_input_bytes());
                }
            }
            Step::Attention => {
                schema.insert("attention", plan.attention().query_bytes());
            }
            Step::Add(_, _, output) => {
                schema.insert(output, active(H));
            }
            Step::SwiGlu => {
                schema.insert("post_swiglu", active(FF));
            }
        }
    }
    schema
}
