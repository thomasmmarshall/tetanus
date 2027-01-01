# Qwen3 residual and SwiGLU · Synthetic screen

[Prior work](../../docs/prior-art.md#metal-residual-and-swiglu--2027-01-01) · [Metal](../../crates/tetanus-cli/src/metal_pointwise/ops.metal) · [Independent fixture](../../crates/tetanus-cli/tests/metal_pointwise.rs)

Hypothesis: FP32 residual addition produces the correctly rounded sum on the registered pairs. A split exponential preserves a finite nonzero gated product for x = −100 and up = 2¹⁰⁰, where the direct FP32 denominator overflows.

## Runtime contract

Encode `Operation::Residual` as skip + delta and `Operation::SwiGlu` as SiLU(gate) × up. For x = gate < 0, use e = exp(x/2) and evaluate (x e)(up e)/(1 + e²). Otherwise evaluate (x/(1 + exp(−x))) × up. These are separate pipelines. Keep traces such as `000.residual` and `000.post_swiglu` distinct. Dispatch exactly one thread per logical element on Apple Silicon with nonuniform threadgroups. Use the pipeline SIMD width for the group size.

The caller supplies an active compute encoder and three contiguous FP32 views in input, input, output order. Counts are positive and fit u32. Offsets are four-byte aligned and measured in bytes. Validate spans and reject output overlap. The caller retains all backing memory through completion, orders hazards and checks command status before readback. Charge output separately. There is no intermediate buffer or threadgroup scratch. Do not infer general accuracy for subnormals or arbitrary extremes.

## Controls and stop rule

Cycle the twelve literal pairs in the fixture from the first pair at each length 1, 31, 32, 33, 2048, 6144 and 6145. The SHA-256 of the twelve consecutive little-endian (left, right) FP32 pairs is `ed9b925aaee59db7f5c9137e4469a4b3827e77c99aa2919b9300084d820af6cd`. No random generator, model, development or sealed data. Bind a single shared buffer containing one guard before, between and after the three spans. Initialize output to NaN.

Widen stored values to FP64. Compute residuals by addition and gated values directly as x × up / (1 + exp(−x)). Require finite outputs throughout. Compare residuals to the rounded FP32 oracle. For the gated product require numerical zero for zero targets and the correct sign and a nonzero result otherwise. For x = 100 the denominator rounds to one, so require −300 exactly. Check all inputs and guards. Stop on any discrepancy, missing write, invalid binding accepted, device failure or zero tests. Record count, maximum absolute error, first worst index and RMS against FP64 per operation and length. These error statistics remain Unchecked pending numerical review.

Use the locked default test profile, MSL 2.4, fast math off and precise exponentials. Run host tests and doctor separately. With an exclusive grant only, run

```sh
MTL_DEBUG_LAYER=1 cargo test --locked -p tetanus-cli --test metal_pointwise gpu::synthetic_pointwise -- --ignored --exact --nocapture
```

Record SHA, device, OS, Rust version, pipeline widths and all 14 aggregate rows. No inference or timing.
