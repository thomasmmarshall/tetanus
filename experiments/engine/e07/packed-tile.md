# E07 · Four-token native packed projection

The candidate computes four token rows per packed weight row in one SIMD group. The hypothesis is that sharing the packed weight load and decode across prompt tokens can reduce repeated decoder work while preserving each token's output. The [serial control](../e05/serial-prefill.md) encodes the existing packed matvec once per token into the same encoder, with one command buffer for the whole projection.

Both paths consume the original Q4_K or Q6_K GGUF blocks with 256 columns per block. They use the same Q4_K scale and minimum and Q6_K signed-scale helpers, FP32 operands and accumulator, no contraction, matching SIMD widths and the same per-token element and lane reduction order. The tiled path reads only valid activations in its final group and initializes no additional global or threadgroup scratch buffer. Its register and spill footprint belongs to the compiler.

Inputs and outputs are contiguous token-major F32 rows. Packed weights preserve their native byte stride, including gaps between weight rows. Both paths use the caller's encoder and retain the same buffer range and lifetime contract. The device receives one two-dimensional dispatch for the candidate with one workgroup per pair of output row and group of up to four tokens. The identical matvec comparison uses one dispatch per token on the same input, output and packed weights.

## Exact screen

Reuse the serial synthetic packed controls, including both formats and 1, 3, 4, 5 and 17 tokens. Compare each output element across the serial path, the tiled path and the independent exact expected values. Reject invalid binding ranges and preserve output sentinels. Stop on the first missing or nonfinite output, mismatch, padding change or Metal failure. These are existing synthetic inputs. No development or sealed data and no numerical acceptance tolerance is introduced.

Use `cargo test --locked -p tetanus-cli --test packed_metal` for the host preflight. After an exclusive grant, run `cargo test --locked -p tetanus-cli --test packed_metal -- gpu::prompt::tiled_packed_prompt_matches_serial_and_independent_scalar_control --exact --ignored --nocapture`. Require one executed test and all 420 exact logical outputs across both formats, plus sentinel preservation and identical pipeline execution widths.

The source-level intent is fewer repeated packed weight visits and unpack operations. Cache effects, compiler register pressure and scheduling determine device performance.

## Physical exact screens · 2027-01-01

On the eight-GPU-core Apple M2 with 8 GB unified memory, macOS 27.3.1 (26C91) and Rust 1.101.0, both registered commands ran one test and passed. Both used the locked default Cargo test profile, runtime MSL 2.4, fast math off and contraction disabled. The [serial command](../e05/serial-prefill.md#reproduction) enabled Metal API validation. The tile command above used its default environment.

| Screen | Revision | Logical outputs | Maximum absolute error |
|---|---|---:|---:|
| Serial versus independent FP64 scalar | `05872b0277897e9ff558b848e17f5a989d1911c8` | 420 | 0 |
| Tile versus same-revision serial and independent FP64 scalar | `f097727013d1499b630c04682bbc159c851c5b2b` | 420 | 0 |

Each screen covers the same 2 × 7 × (1 + 3 + 4 + 5 + 17) logical outputs. The second screen recomputes the serial control in its own build. It checks equal pipeline execution widths per format. Both formats passed every length, including the one-token final groups at lengths 5 and 17. No sentinel, invalid-binding or completion check failed. The first fixture design had exceeded the host exact-sum budget before GPU execution. The retained dyadic gains passed the term and absolute-sum checks in the serial protocol.

These are exact synthetic controls with 768 input columns. They do not establish mixed-magnitude accuracy or performance. The four-token path remains a candidate until matched measurements are available.
