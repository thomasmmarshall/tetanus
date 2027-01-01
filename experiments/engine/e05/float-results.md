# E05 · Floating-point calibration results

[Protocol and fixture provenance](float-calibration.md) · [All 152 aggregate rows](float-calibration.csv)

On 2027-01-01, the physical 8 GiB Apple M2 (Mac14,2, arm64) ran the registered calibration at `5b8c4ace55f3984db88e7a85a1a182065aa1ea54` under macOS 27.3.1 (26C91) with Homebrew Rust 1.101.0 and default locked Cargo test flags. Runtime MSL 2.4 used fast math and FMA contraction disabled. Metal API Validation was enabled and both packed pipelines reported 32 lanes per SIMD group. The exact test filter ran one calibration test with one pass and five tests filtered out. The test completed its command, archive and zero-control checks. The comparison helper reported the floating-point errors as unchecked.

The seed 17 archive matched the frozen 4,992,612-byte input digest `af4a880c6d995f5a869e13308730f6f04ec138f9e2c0a5637156c04f67a5bd3e`. The independent control used Homebrew GGML 1.4.0 with library SHA-256 `c4c89acdfe0aa6bd4fddc01002b5d3a67b01758e32b0c1c1c5c794b9cfced624` and compensated Python F64 dot products over decoded F32 values. Seed 29 stays reserved for development.

| Format | GPU path | Cases | Outputs | Max absolute error | Largest case RMS | Max relative error away from cancellation | Max absolute error / (uA) |
|---|---|---:|---:|---:|---:|---:|---:|
| Q4_K | Packed | 38 | 266 | 11,443.79 | 4,325.35 | 2.0105e-5 | 1.6764 |
| Q4_K | Materialized | 38 | 266 | 58,758.72 | 22,208.71 | 3.8466e-5 | 7.6595 |
| Q6_K | Packed | 38 | 266 | 43,268.32 | 16,353.89 | 1.4653e-5 | 1.1024 |
| Q6_K | Materialized | 38 | 266 | 187,908.24 | 71,022.64 | 3.8960e-5 | 5.6946 |

For each case, RMS is the square root of the mean squared absolute error across its seven output rows. The table takes the largest case RMS in each group. The relative column includes outputs with `A > 0` and `abs(reference) >= A / 1024`, where `A = Σ abs(wⱼ × xⱼ)` and `u = 2⁻²⁴`. The normalized column includes all outputs with positive A.

All four format/path groups produced exact zeros on the zero-input and exact-cancellation controls. The largest absolute errors occurred on mixed-magnitude cases. Near cancellation still removed information in the F32 paths. For example, the packed Q4_K path returned zero for the 256-column, 144-byte stride case's worst row, whose reference was about −29.52 and A was about 3.95e11. Report absolute and magnitude-normalized errors alongside the relative column when comparing the paths. The relative cutoff excludes this example. These observations calibrate the registered synthetic inputs. Acceptance bounds, development results and model-level conclusions remain open.

The CSV contains one row per format, case and path and has SHA-256 `d808bd32e1e8072b5e987d54304ef5c5de2df20e83e0e4d8e9d27f36b3ac4cdf`. The [protocol](float-calibration.md#reproduction) gives the exact extraction command. The export was checked for full case/path coverage, seven outputs per case/path, finite numeric summaries, worst-row error reconciliation and the null diagnostics for zero work. Raw device logs and the synthetic archive remain local.
