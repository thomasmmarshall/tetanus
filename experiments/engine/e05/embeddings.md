# E05 · Packed embedding lookup

[Packed decode](protocol.md) · [Prior work](../../../docs/prior-art.md#e05-packed-embedding-lookup--2027-01-01)

**Hypothesis.** Direct Metal expansion of selected native GGUF Q4_K and Q6_K embedding rows yields exactly the same F32 bits as independent GGML row dequantization. The request order controls output row order, including repeats.

## Operator contract

Use `PackedEmbeddings` and the checked `PackedShape` descriptor. Supply the original packed table binding, nonempty host token IDs, and a four-byte-aligned output binding. Each output row is contiguous F32 and the next row starts immediately after it. The host validates the entire declared table span and output span, all token IDs, devices and overlapping bindings before touching the compute encoder. Rows can include byte-stride padding. The last packed row ends at its final block. The caller owns resource lifetimes, visibility and command completion.

The lookup binds selected weight offsets directly, encodes one dispatch per requested row and uses one threadgroup of one SIMD group per K block. The shaders reuse the Q4_K and Q6_K coefficient readers from matvec. Lookup has separate pipeline states and requires no scratch or GPU token-ID buffer. The API only accepts native row-major K blocks with a column count divisible by 256.

## Exact control and stop rule

[Generate](embedding_fixture.py) each 43-row synthetic table with SplitMix64 state initialized to `11 XOR (GGML type ID << 56) XOR columns`. Use 512 columns with one-byte row gaps and 2048 columns with tight packing. There are two tables per format. Decode actual packed slices at positions 0, 41 and 42 using the separate GGML implementation, requiring distinct finite expanded rows. GPU requests are `[0]`, then `[0,42,42]`, then `[41]` for each table. Use a byte-offset weight start of 1 and an output start of 4 bytes. Verify that the entire batch `[0,43]` is rejected and writes no prefix, that weight/output overlap is rejected, and that output sentinels survive every command.

Require a successful command and bit-for-bit equality for all 25,600 output coefficients, including repeated rows. Stop at the first invalid binding accepted, unexpected write, nonfinite value, Metal failure or differing coefficient. These are synthetic operator controls. They use no actual model weights, calibration or development partitions, tolerance selection or timing.

## Reproduction

The offline generator uses the pinned Homebrew GGML 1.4.0 library described in the [calibration protocol](float-calibration.md#reproduction). Use an exclusive physical Mac slot for the two explicitly opted-in GPU screens. Both use the default locked Cargo test profile and runtime MSL 2.4 with fast math and FMA contraction disabled. The test verifies the SHA-256 of the actual bounded archive before creating any GPU resource.

```sh
python3 -B experiments/engine/e05/embedding_fixture.py /tmp/e05-embedding-fixture.bin
shasum -a 256 /tmp/e05-embedding-fixture.bin
cargo run --locked -- doctor
TETANUS_E05_EMBEDDING_FIXTURE=/tmp/e05-embedding-fixture.bin MTL_DEBUG_LAYER=1 \
  cargo test --locked -p tetanus-cli --test packed_metal \
  gpu::embedding::decode_embedding_rows_exactly -- --ignored --exact --nocapture
MTL_DEBUG_LAYER=1 cargo test --locked -p tetanus-cli --test packed_metal \
  gpu::compare_packed_and_materialized -- --ignored --exact --nocapture
```

Require digest `81cbc71ae9fdcd785bafd1fde1b7231e098cb8fd2a2fd83baea3df91ace72be3` for the 213,816-byte archive. Each GPU filter should run exactly one test. Record exact source revision, hardware, Metal runtime, Rust version and output counts. Model integration can then compare the embedding stage against real GGML rows for the same token sequences after manifest verification.

## Physical synthetic screen · 2027-01-01

On 2027-01-01, the physical 8 GiB Apple M2 (Mac14,2, arm64) ran the synthetic embedding protocol at `8fab66f6d41faf45f6b6ea60aed234f85780b5da` under macOS 27.3.1 (26C91) with Homebrew Rust 1.101.0 and default locked Cargo test settings. The runtime compiled MSL 2.4 with fast math and FMA contraction disabled. The logs confirm Metal API Validation and one passing physical test per exact filter, with seven other tests filtered out in each run.

| Screen | Comparisons | Maximum absolute error |
|---|---:|---:|
| Q4_K direct row expansion versus GGML F32 bits | 12,800 / 12,800 exact | 0 |
| Q6_K direct row expansion versus GGML F32 bits | 12,800 / 12,800 exact | 0 |
| Same-source packed matvec and materialized regression, both formats | 504 / 504 exact | 0 |

The embedding fixture digest was `81cbc71ae9fdcd785bafd1fde1b7231e098cb8fd2a2fd83baea3df91ace72be3` (213,816 bytes), generated with the independently verified Homebrew GGML 1.4.0 library. Requests selected `[0]`, `[0,42,42]` and `[41]` from 43-row tables at both widths, including byte-stride padding. The out-of-vocabulary batch wrote no prefix, overlapping bindings were rejected and sentinels survived. Both packed matvec pipelines reported 32 SIMD lanes per row. These results validate the synthetic operator and the existing exact matvec regression. Full-model embedding parity and prompt performance remain open.
