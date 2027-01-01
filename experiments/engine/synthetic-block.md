# One Qwen3 block at position zero

**Offline setup.** Test whether the existing encoders can share a disjoint, checked layout for a single synthetic token. There is no model binding, execution grant, numerical acceptance or timing in this change.

[Host layout](../../crates/tetanus-cli/tests/support/synthetic_block.rs) · [Encoder](../../crates/tetanus-cli/tests/support/synthetic_block_metal.rs) · [Analytical CPU values](../../crates/tetanus-cli/tests/support/block_oracle.rs) · [Tests](../../crates/tetanus-cli/tests/synthetic_block.rs)

## Host contract

Use 2,048 input channels, 16 query heads and eight KV heads of width 128, and 6,144 MLP channels. Count steps from zero in the fixture's fixed schedule. Input i is ((i mod 31) − 15)/16. Gain i at step s is 1 + ((i + s) mod 5)/16. Use FP32 epsilon 1e−6. Each Q4_K matrix row r has one nonzero coefficient (1 + ((r + s) mod 7))/8 at column (17r + 37s) mod K. Store a binary16 block scale of 1/8, unit subscale at that group, one nonzero code and zero minima.

The oracle computes sparse products directly in FP64 without decoding weights or traversing the Metal schedule. At absolute position zero RoPE is the identity. For the cache, round the oracle through FP32 to nearest-even binary16, then widen the stored values. Each query head h sees only one position and therefore returns V from KV head floor(h/2). The first residual adds the attention projection to the original input. Normalize again, multiply SiLU(gate) by up, project down and add the first residual.

The nine row-major views in `TAPS` retain Q/K norms, rotated Q, stored K and V, attention, post-attention residual, post-SwiGLU and final block residual. Offsets and lengths from `span` are bytes. Cache views use little-endian binary16. Other views use little-endian FP32. CPU values describe the mathematical fixture and may differ from FP32 device intermediates before cache rounding. No integration tolerance is inferred.

## Command boundary

For any separately authorized execution, initialize a tracked buffer at offset zero with the entire `BlockFixture::bytes()` image. Call `BlockPipelines::encode` on one serial encoder on the same device. The caller discards the entire command on an encoding failure. The caller owns submission and must hold resources and backing through successful completion before reading or reusing storage, including on cancellation. Every tensor has a dedicated 256-byte-aligned span. There is no scratch reuse. The closed layout assumes exactly this schedule.

Run `cargo test --locked -p tetanus-cli --test synthetic_block` for portable checks. Require every packed row to match its analytical coordinate and coefficient. Check distinct nonzero KV heads, nonoverlap, full extents and sentinel gaps. Use mock writes to exercise the readback guard. Reject nonfinite or missing outputs, short spans, changed inputs or guards, position-zero Q differences and incorrect attention routing. Numeric equality permits either sign of zero. A structural pass alone cannot establish the numerical contents of a block. Stop on the first failed control. No seeds or reserved data are involved.

[Prior work](../../docs/prior-art.md#synthetic-metal-block-composition--2027-01-01)

## Independent bindings at position zero

The hypothesis is that changing placement preserves the same schedule and observable values. Keep the original Q4_K image as a control. Its encoder now maps each fixture span to a `NamedBinding` and delegates to `BlockPipelines::encode_named`. Supply the exact names in `STEPS`, including separate `v`, `k_cache_f16` and `v_cache_f16` storage. Supply a buffer, buffer-relative byte offset and logical byte extent for every name. Only the seven matrices carry a `PackedShape`, individually Q4_K or Q6_K. The input, gains and matrices are read-only. Keep all destinations distinct for the full command. Different buffer objects must have disjoint backing even when created from the same allocation. The host can check overlap within a buffer but cannot establish this across object identities.

For fresh token [0], compare flattened head-major Q and K norms, Q and K rotation, V, widened stored K and V, attention and block residual. The pre-cache F32 `k_rope` view aliases `k_norm` only at position zero. Read each completed logical span without padding. First check that the GPU's own F32 V rounds to the stored binary16 V. Compare independent CPU and GPU taps separately, retaining count, maximum absolute error, RMS, first worst coordinate and first numerically unequal coordinate. Either sign of zero compares equal for numerical differences. Matching attention against the stored V alone misses a simultaneous permutation of V and its query groups. Keep the independent V comparison even when both structural checks succeed.

Stop on invalid bindings, completion failure, missing or nonfinite data, shape disagreement or failed exact controls. Independent differences remain Unchecked. These are offline guards. No model execution, tolerance, dispatch timing or development seed is authorized here.

## Composed position-zero screen

Hypothesis: one tracked arena and 30 distinct tracked buffers produce identical bytes for the same synthetic block. Run the arena first, then the separate-buffer placement with 256 guard bytes on both sides of each tensor. Both use the same pipelines, locked default test profile, existing per-operator MSL settings and serial schedule. Require four-byte offsets for both half caches, matching the RoPE and attention bindings. The controls use the fixed analytical fixture above, without weights from a model or a random seed.

After explicit exclusive admission on a physical Apple Silicon Mac, run exactly once:

```sh
MTL_DEBUG_LAYER=1 cargo test --locked -p tetanus-cli --test block_screen -- --ignored --exact composed_position_zero --nocapture
```

Require one executed test. Stop on command failure, incomplete writes, nonfinite values, changed immutable bytes or guards, failed rotation, cache or routing checks, missing reports or the first different placement byte. Check V rounding including signed zero and K against rounded normalized K at zero allowing either zero sign. Retain the nine independent tap reports per placement, including the first difference, worst coordinate, maximum absolute difference and RMS. From the same readbacks record post_swiglu count, nonfinite count, sum of absolute values accumulated in F64 and maximum absolute error against the analytical F64 oracle. Keep cross-backend comparisons Unchecked. Record the exact commit, environment and aggregate rows after execution. No timing or real-model conclusion follows from this control.
