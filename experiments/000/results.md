# M2 compute and file reads · 2027-01-01

[Protocol](protocol.md) · [Raw aggregates](m2.csv) · [Source](../../crates/tetanus-cli/src/hardware.rs)

Commit 29aba73, stock Cargo release profile with Rust 1.101.0 arm64, runtime Metal source compilation, Apple M2 (8 GPU cores, 8 GB unified memory), macOS 27.3.1, internal APFS SSD, AC power. Seed 1. No model. Thermal state nominal on entry, no stop conditions triggered. Each row represents 30 samples after five warmups. Logical GB/s = matrix bytes divided by median seconds and 10⁹.

| Matrix size | Scalar Rust GB/s | Metal host GB/s | Metal GPU GB/s | GPU checksum GB/s |
|---|---:|---:|---:|---:|
| 16 MiB | 4.78 | 27.15 | 59.15 | 56.34 |
| 64 MiB | 4.73 | 53.07 | 73.01 | 75.08 |
| 256 MiB | 4.74 | 75.50 | 84.51 | 84.83 |

At 64 and 256 MiB the GPU matvec reached 97.3% and 99.6% of the corresponding checksum throughput, above the 70% screen. That supports a memory-traffic hypothesis for these F32 kernels. Physical DRAM traffic and quantized decode remain separate questions. Empty-dispatch median host times ranged from 215 to 287 µs. The scalar control is a correctness reference, with no Accelerate comparison.

**Storage limitation.** The 256 MiB file yielded 15.68 GB/s buffered and 15.47 GB/s with the no-cache hint. The 1.4% difference in medians provides no useful separation of the cache states. Both observations are application read rates. We cannot infer physical SSD bandwidth or the cost of loading nonresident weights from them. Future offload tests need independent device-read counters.
