# E05 · Packed decode correctness

[Task](../tasks.md#e05--is-packed-decode-competitive) · [Prior work](../../../docs/prior-art.md#packed-gguf-decode-on-metal--2027-01-01)

**Hypothesis.** A batch-one Metal matrix-vector product using original Q4_K or Q6_K bytes and FP32 arithmetic gives the same outputs as independently materialized FP32 weights on exact dyadic fixtures. Every output is the dot product Σⱼ wᵣⱼ xⱼ for one row r.

| Format | Values per block | Bytes per block | Weight equation |
|---|---:|---:|---|
| Q4_K | 256 | 144 | w = d × s × q − dmin × m, with 32 weights per scale/minimum pair |
| Q6_K | 256 | 210 | w = d × s × (q − 32), with 16 weights per signed scale |

Scales d and dmin are little-endian binary16. Weights remain packed in GPU memory. Each threadgroup has one SIMD group and computes one row. The caller supplies input, output and weight buffers and retains and synchronizes them through completion. No per-dispatch scratch or persistent plan is required beyond the two pipelines. F32 model weights, normalization and embedding lookups are separate operations. The supported matrix contract has positive rows and columns, columns divisible by 256, and a byte stride at least the size of a packed row. Output and input are contiguous F32. The weight start may be byte-aligned. The two F32 spans require four-byte alignment.

The [fixture generator](../../../crates/tetanus-cli/tests/packed/fixture.rs) builds exact dyadic weights and activations from row and block numbers before packing. Each format uses dense 1×256, 7×512, 7×768 and 33×6144 cases, a 1×256 sparse activation case with a subnormal binary16 weight scale, and eleven one-hot activation probes in a 7×512 matrix. This covers the scale groups, bit planes, row gaps, a byte-offset weight start and nonzero float buffer offsets. The output shares a buffer with the disjoint input span. Check the input and sentinel values around the output. Reject invalid dimensions, overflowing spans, short bindings, misaligned float bindings and overlapping bindings.

**Metric and stop rule.** Compare packed Metal outputs with a materialized FP32 Metal product and the scalar sum over the original values. Require finite, exact equality for all 126 output rows per format and per GPU path. The fixture verifies each term is a multiple of 2⁻¹⁰ in the ordinary cases or 2⁻²⁷ in the tiny case, with the sum of absolute terms below 2²⁴ in those units. Every partial FP32 sum is therefore exact for these inputs. Stop at the first incorrect output, invalid binding accepted or command failure. These are deterministic synthetic development checks with no RNG, model, calibration or sealed data. The exact bound does not apply to arbitrary inputs or whole-model logits.

## Reproduction

Use the default locked Cargo test profile. Both shaders compile at runtime via the macOS Metal framework as MSL 2.4 with fast math and FMA contraction disabled. Each packed dispatch uses one threadgroup of one hardware SIMD group per row, with no scratch buffers.

```sh
scripts/check
cargo run --locked -- doctor
MTL_DEBUG_LAYER=1 cargo test --locked -p tetanus-cli --test packed_metal gpu::compare_packed_and_materialized -- --ignored --exact --nocapture
```

Run the explicit shader test only with a physical Mac slot. Require one executed GPU test and record the OS, runtime, Rust version, pipeline width, GPU status and source revision. Timing and threadgroup tuning depend on E00 and a separate preregistration and measurement slot.

## Host fixture cross-check

The fixture arrays were independently checked against Homebrew `libggml-base` 1.4.0 using its Q4_K and Q6_K row dequantizers. All 251,648 values per format agreed with the materialized control. Each stored row was read separately with its actual stride.

For the input digest, traverse `cases()` in generator order. For each case append four little-endian u64 values for the GGML type ID (12 or 14), rows, columns and packed span length. Append the packed span including row gaps, then the input as little-endian F32. For the control digest concatenate the expanded row-major weights as little-endian F32 in the same case order.

| Artifact | SHA-256 |
|---|---|
| Packed input archive | `0a3f48544c2e09dfa865df4164d94f28cba11e9704f9df13a10448fd2ba2c931` |
| Materialized control archive | `00d94cd9eac44ea45fea4c66438322a3f181916a05a418216109df3ed9b9a263` |

## Physical Metal results · 2027-01-01

At revision `a41748445affe4096ecd2bf6c44ffabb36df2568`, the physical 8 GiB Apple M2 (Mac14,2, arm64) ran the explicit test under macOS 27.3.1 (26C91), using the system Metal runtime and Homebrew Rust 1.101.0 with locked default Cargo test flags. The log confirmed Metal API Validation was enabled. Both packed pipelines reported 32 SIMD lanes per row. The test ran once, with one pass and three host tests filtered out. The doctor separately passed the existing square, F32 matrix-vector and streaming checks.

| Format | Matrices | Packed exact outputs | Materialized exact outputs | Maximum absolute error (both) |
|---|---:|---:|---:|---:|
| Q4_K | 16 | 126 / 126 | 126 / 126 | 0 |
| Q6_K | 16 | 126 / 126 | 126 / 126 | 0 |

Counts follow from the completed fixture loop and exact comparisons in [the GPU test](../../../crates/tetanus-cli/tests/packed/gpu.rs). All same-buffer overlap probes rejected the invalid bindings and all sentinels survived. The shader and fixture source match the tested revision. No model, seeds, throughput, energy or general FP32 accuracy conclusions are part of this result.
