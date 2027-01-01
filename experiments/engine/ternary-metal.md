# T02 · Synthetic packed ternary Metal screen

[Study](ternary.md) · [Prior work](../../docs/prior-art.md#ternary-core-on-apple-silicon--2027-01-01) · [Host fixtures](../../crates/tetanus-cli/tests/ternary_metal.rs) · [Metal kernels](../../crates/tetanus-cli/tests/ternary/matvec.metal)

**Hypothesis.** Direct group decoding produces the same FP32 dot products as independently expanded FP16 rows for both group widths, including incomplete final groups. This untimed check precedes the Q4 and full-layer comparisons. It does not settle the training gate.

## Controls and metric

Use seven synthetic rows and FP16 activations. Each group of G weights has G/4 code bytes in low-pair-first order, then two bytes of little-endian FP16 scale. Row stride is ceil(K/G) × (G/4 + 2) bytes for K columns. The last group is zero-padded. A host guard rejects unknown widths, invalid lengths, negative nonzero or nonfinite scales, reserved code 11 and nonzero padding before any upload.

On the host, derive expected sums from signs, activations and scales before packing. Decode each packed element separately and compare with the expanded control. In Metal, each SIMD group computes one row with FP32 accumulation. One kernel reads codes directly. The other reads independently constructed dense FP16 rows. Initialise output slots to NaN to catch missing writes. Compare both outputs to the host sums.

Use G in {64, 128} and K in {1, 3, 4, 5, G−1, G, G+1, 2G+3, 4096, 4097}. Use constant, alternating and isolated signs, including either side of the first group boundary and the last column. Add a literal G=64, K=5 cross-check shared with the T01 design. Its first two rows give 1.75 and −5. Five zero rows complete the dispatch. No model, random seed, calibration or sealed data.

**Stop rule.** Require zero absolute error at every output across 21 cases per kernel. All terms are multiples of 1/128 and each has magnitude at most 4. Even summing absolute magnitudes in units of 1/128 gives at most 4097 × 4 × 128, below 2²⁴, so reduction ordering cannot introduce rounding in these cases. Stop on the first invalid binding accepted, device failure or numerical discrepancy. This bound does not extend to general FP16 data, subnormal arithmetic or real model shapes.

## Reproduction

Only after a run slot is granted, from this worktree:

```sh
cargo test --locked -p tetanus-cli --test ternary_metal
scripts/check
```

Then on the physical Apple Silicon Mac with Metal access:

```sh
cargo run --locked -- doctor
cargo test --locked -p tetanus-cli --test ternary_metal gpu::compare_packed_and_expanded -- --ignored --exact --nocapture
```

Require the GPU test named `gpu::compare_packed_and_expanded` to execute and pass. It is compiled only on macOS and ignored by default. A zero-test report or hosted VM cannot establish GPU correctness. The doctor exercises existing hardware checks separately. Record hardware, OS, revision, Rust version, flags, commands, pass counts and any failures with the result. No inference, model downloads or performance measurements are part of this screen.

## Host check · 2027-01-01

On Apple M2, macOS 27.3.1 and Homebrew Rust 1.101.0, the initial T02 change based on `27d9e09` passed both host tests under the standard Cargo test profile with `--locked`. All 21 synthetic matrices matched the exact expanded values and dot products. Invalid bindings were rejected. The existing debug doctor passed the square, F32 matrix-vector and streaming checks. The dedicated GPU test was ignored as planned. The subsequent physical screen covers shader compilation and GPU arithmetic.

## Physical Metal results · 2027-01-01

On a physical Apple M2 running macOS 27.3.1, commit `2d5f61efa186a56f16c4591a46e6235d57820966` passed the commands above with Rust 1.101.0 and default Cargo dev and test settings. The doctor passed square, F32 matrix-vector and streaming checks. Both shaders compiled. The exact GPU filter ran one test, `gpu::compare_packed_and_expanded`, with one pass, zero failures and two host tests filtered out.

The [GPU assertions](../../crates/tetanus-cli/tests/ternary/gpu.rs) checked seven outputs for each of 21 fixtures per kernel. All 294 comparisons matched the host sums exactly. The [aggregate counts](ternary-metal.csv) follow from the completed fixture loop and exact equality assertions. Keep both paths for comparison with Q4. This untimed screen leaves full-layer performance, energy and the [training gate](ternary.md) open.
