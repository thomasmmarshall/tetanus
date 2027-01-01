# E07 dense prompt multiplication

The first E07 component is a reusable Metal projection over dense FP32 views. Each threadgroup computes up to 16 token rows by 16 output rows, staging two 16×16 FP32 input tiles for each reduction step. For input width `K` it computes

\[
Y_{t,r} = \sum_{k=0}^{K-1} A_{t,k} W_{r,k}.
\]

The scalar control uses the same FP32 fused multiply-add order, caller buffers and one dispatch per chunk. It independently reads both operands for each output element. The tiled variant uses zero global scratch and 2,048 bytes of static threadgroup storage. The scalar control has zero static threadgroup scratch. The arena must budget the caller's dense weights, activations and output separately, including any conversion copy. A single projection can use a bounded staged weight buffer without materializing a model.

## Correctness screen

**Hypothesis.** Tiling reuses loaded elements without changing their placement or results on finite exact fixtures. **Primary metric.** Maximum absolute error across valid cells versus a separate integer dot product, with an exact bound of zero. Every output cell must be finite and padding must retain its sentinel. Stop at the first mismatch, rejected valid configuration, admitted invalid binding or Metal failure.

| Tokens | Output rows | Reduction width |
| ---: | ---: | ---: |
| 1 | 1 | 1 |
| 15 | 16 | 17 |
| 16 | 17 | 15 |
| 17 | 15 | 16 |
| 127 | 19 | 27 |
| 128 | 32 | 32 |
| 129 | 31 | 33 |
| 512 | 33 | 31 |

The [test source](../../../crates/tetanus-cli/tests/metal_prompt.rs) defines deterministic development fixtures with no random seed. Activations are scaled integer multiples of 1/1,024, including a mix of magnitudes and small results from cancellation. In units of 1/1,024, products and partial sums have magnitudes bounded by 33 × 9 × 128 × 5 = 190,080, below 2²⁴. They are exactly representable in FP32. Thus the exact bound applies to these inputs only. Run scalar and tiled over the whole fixture and tiled with chunk size 16 for lengths up to 17 and 128 for the remaining cases. Use nonzero byte offsets, NaN input padding, output sentinels, uneven strides and truncated final padding on both read buffers. Also require error returns for misaligned and short bindings and overlapping output spans. Host tests exercise arithmetic and shape rejection in ordinary CI. There is no sealed data, model or floating tolerance calibration in this screen.

Run `cargo test --locked -p tetanus-cli --test metal_prompt prompt_projection_matches_integer_oracle -- --exact --ignored --nocapture` on the physical M2 after a direct coordinator grant. This checks numerical results. Use the Cargo test profile with the lockfile and no extra compiler flags. The macOS Metal runtime compiles MSL 2.4 from source with fast math disabled. Both kernels explicitly call `fma`. Record the device, system build, Rust toolchain, both pipeline execution widths, exact commit and outcome below. Keep raw diagnostic logs local.

SHA-256 digests cover the complete uploaded input buffers in little-endian FP32. Each starts with three padding elements of bits `0x7fc00000`. Activation and weight row strides are `K + 3` and `K + 5`. Padding between rows uses the same bits, and the upload ends at the last value.

| Tokens | Activation bytes | Weight bytes |
| ---: | --- | --- |
| 1 | `a6086bf4563f78723d0edb9d57df1062db6959c0c4f6d84fe45052ef764b099e` | `d407963eb71294eb8d60beb4a47985d04d4c3b88ca3f7a4b294ee308bb24fc9c` |
| 15 | `e7f22861e336c873dc8382bc4055753f481dbb28532005c9c5df8644381cfaa3` | `11df99fc5a1a721fa34b61805515c70e06d649fdd8493092a34b70f13f1c0d2e` |
| 16 | `bb035dfbc97ce86443cbbc1a97996831dc75a5c4acb964f690be1d7214a9b0d9` | `b4aaf35bf4b23b414e15ff222dc70bf6090f6ed1699ece9a04f934d75a7a89ed` |
| 17 | `19d36f078b2cf76b29db2fa5e0fe5a904330dcc0dc7ce335e74be3640318473e` | `a210cb64ea2ed43ce0262b95ea5500dff10c108e789e39ef9cb02a6ae65f0edc` |
| 127 | `6e169e06c65295986c5fc5d257ff4d8a478e6d36a21149114533da0f4a019006` | `55fe3df8406603761dafd5ba88269da49a63a00158e10f99f87681917a2c2db0` |
| 128 | `0b387b2681b7ce0e6cfdbdff3f4d351aa3933a0543be937596b235f14948ea9d` | `9cce18bdc9a0d2883ef7c651224d0794e6d872faf08897ad1e8d37ba9df06c6c` |
| 129 | `6746e016427fea1e39f76166ff67cf4defdfcb0f01dcaca47fdf28c484281a4b` | `b7360eaed482d66b142fbf378ec388507693bc7ee106ab53b0bfa6d7b8d417fb` |
| 512 | `d68908817287dc4e7a6a9da7f4a402bdd27c427820d9c9f94c1f91669cc37f14` | `b08a5d051edf58f2ec97af3a5e4da5d9c32fbc7202339712df8400a4bf340215` |

## Integration contract

- Activations are token-major, weights are output-row-major and outputs are token-major. Dimensions and row strides are passed in elements. Bindings use byte offsets aligned to the FP32 element size. The dispatch bounds each matrix's last valid element to a 32-bit index.
- `PromptMatmul::encode` uses the caller's compute encoder. Submission, resource lifetime, hazard tracking, synchronization, status checks and reuse belong to the runtime. The call validates device identity, buffer spans and output disjointness within the same buffer.
- Packed GGUF weights, floating-point error calibration, causal attention, and Qwen3 integration require separate acceptance. No inference throughput, actual peak process footprint, or energy claim follows from the scratch calculation. A performance comparison awaits E00 and a separately frozen timing plan.

## Results

The physical Apple M2 passed the existing doctor and the dedicated GPU test on `b9848bd15789dc2a95287815133abfbca730fa73`, macOS 27.3.1 (26C91) and Homebrew Rust 1.101.0. The Metal runtime reported 32 threads per SIMD group for both pipelines. The debug test profile ran one E07 test with one pass.

| Variant | Shapes | Compared outputs | Maximum absolute error |
| --- | ---: | ---: | ---: |
| Scalar, whole | 8 | 28,172 | 0 |
| Tiled, whole | 8 | 28,172 | 0 |
| Tiled, chunked | 8 | 28,172 | 0 |

The later Clippy-only divisibility change preserved all 16 operand buffers byte for byte and matched the input hashes above. All checked outputs were finite. All padding sentinels survived, and all three invalid bindings were rejected before dispatch. No throughput or power series was collected.
