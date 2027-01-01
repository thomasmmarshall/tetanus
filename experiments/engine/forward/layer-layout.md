# E10 · Three-position activation layout

**Hypothesis.** A tracked serial encoder can reuse per-layer scratch without losing the three diagnostic positions. The portable check models the writes before any physical execution. Use the same 28 layers and Qwen3 dimensions for [3], [1,2], [2,1] and [1,1,1]. Start each partition with a fresh arena. This is a diagnostic fixture. It does not prescribe keeping every logit during ordinary prefill.

Use `LayerLayout::new(plan, trace_key)` for each chunk with capacity three. Keep the same trace setting throughout. Initialize guards to 0xa5 and poison unwritten floating outputs and cache slots with 0xff. Write embeddings to layer zero's input. Supply immutable matrices and learned gains separately. Bind each activation with the byte range returned by `span(layer, name)`. For F32 values with width W, active bytes begin at base + 4 × W × start and occupy 4 × W × T bytes. Both F16 caches bind their entire three-position span at position zero. Only the absolute append interval may change. The caller must enforce ordered appends without gaps or repeated positions.

Retain all backing through completion. Use a tracked serial encoder with each layer ordered after the preceding layer's reads and writes. Do not use untracked or concurrent encoders with this schedule. Scratch lives through the layer's last GPU access, inclusive. Two alternating residual slots live through the next layer and each next input reads the preceding output directly. Persistent residuals at 0, 13 and 27 have separate storage. Retain block-zero normalized Q/K, rotated Q, optionally rotated K, V and attention. Each layer's cache pair stays resident. Never treat a nonzero normalized K as a rotated K. Use tracing for all nine taps.

Use `final_norm()` and `logits()` for active writes after layer 27. After successful completion, use `full_span` for retained data and `full_final_norm()` and `full_logits()` for all three rows. Discard partial results and invalidate the cache on failure. Do not let the host read or reuse backing before completion, including cancellation. Internal dependencies must enforce the GPU access order assumed by the lifetime audit.

## Portable controls

Run `cargo test --locked -p tetanus-cli --test layer_layout --test layer_schema --test layer_audit`. Check alignment, exact active offsets, stable cache bases, disjoint live ranges, whole-slot reuse, 16-byte minimum gaps, immutable guards and retained writes. Reject malformed capacities, partial aliases and reuse at an inclusive endpoint. Stop at the first failure.

| Trace mode | Planned bytes including guards | KV bytes | Raw logits bytes |
|---|---:|---:|---:|
| Off | 2,938,384 | 344,064 | 1,823,232 |
| On | 2,963,472 | 344,064 | 1,823,232 |

Counts are deterministic layout arithmetic for 28 × 2 × 3 × 1,024 half elements and 3 × 151,936 F32 logits. They exclude weights, staging, CPU references, command resources and allocation overhead. The controls measure neither resident memory nor speed. No model, random seed or physical execution is involved.
