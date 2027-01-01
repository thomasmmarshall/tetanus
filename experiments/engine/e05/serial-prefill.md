# E05 · Serial packed prefill control

[Packed decode](protocol.md) · [Prior work](../../../docs/prior-art.md#e05-serial-packed-prefill--2027-01-01)

**Hypothesis.** Repeating the existing packed matrix-vector shader across tokens in one command encoder gives the exact scalar-control result on the registered dyadic cases. This is a correctness and integration control for a future packed tiled projection.

Use the original packed `W[N,K]` with byte stride between rows, contiguous token-major F32 `X[T,K]`, and contiguous token-major F32 `Y[T,N]`. Compute `Y[t,n] = Σₖ W[n,k] × X[t,k]`. Validate the complete binding spans, arithmetic, alignment, device and overlap before any command. Use the existing Q4_K or Q6_K Metal pipeline, one dispatch per token and zero scratch buffers. The caller owns command completion and resource ordering. Batch-one entry `encode` delegates to the same implementation. Potential logical weight reads grow with T because each dispatch has a full matrix. Physical traffic and timing remain unmeasured.

## Exact control

Use a seven-row, 768-column packed matrix per format with one-byte row gaps. The [fixture](../../../crates/tetanus-cli/tests/packed/prompt_fixture.rs) reuses the exact logical coefficients from the packed decode fixture and builds a distinct F32 row for each token. Rotate the existing activations by three positions per token and apply gains `[1, −1/2, 1/4, −1]` cyclically. Use `T ∈ {1, 3, 4, 5, 17}` to expose single tokens, complete four-token groups and tails. The independent scalar dot sums logical products in F64. The fixture checks that each term is a multiple of 2⁻¹² and the sum of absolute terms in those units is less than 2²⁴, so every FP32 partial sum can be represented exactly for these inputs.

The test uses a one-byte weight offset, shared disjoint F32 input and output offsets, a truncated destination that must preserve all sentinels and a separate overlapping-binding rejection. Require exact agreement on every output and unchanged guards. Stop on the first invalid binding accepted, modified sentinel, command failure or output mismatch. A complete screen covers 420 coefficients. No real weights, calibration or development partition, RNG or timing.

## Reproduction

```sh
scripts/check
cargo run --locked -- doctor
MTL_DEBUG_LAYER=1 cargo test --locked -p tetanus-cli --test packed_metal \
  gpu::prompt::serial_packed_prompt_matches_independent_scalar_control \
  -- --ignored --exact --nocapture
```

Use default locked Cargo test flags and the existing runtime MSL 2.4 compilation with fast math and FMA contraction disabled. Run the last command only in a directly granted physical Mac slot. Require one executed GPU test and record source SHA, hardware, OS runtime and compiler. The existing packed decode exact test provides the separate single-token regression. See the [paired physical results](../e07/packed-tile.md#physical-exact-screens--2027-01-01).
