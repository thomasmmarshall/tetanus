# Warm inference baseline · 2027-01-01

![Warm throughput](throughput.svg)

[Protocol](protocol.md) · [Revisions, file sizes and SHA-256](../baseline-models.lock) · [Plot source](report.py)

Apple M2, eight GPU cores, 8 GB unified memory, macOS 27.3.1 on AC power. Tetanus 29aba73 with Rust 1.101.0 and stock Cargo release profile. Homebrew llama.cpp 1.2.0 build 13368 at 7b923e60a, Metal and Accelerate. The harness uses the benchmark's default synthetic token stream. No custom seed flag. One fresh process per model in table order, after hardware checks. No thermal warning was reported by pmset. Background OS activity was uncontrolled.

| Model and raw samples | Metal layers | Prompt tokens/s | Decode tokens/s | System swap-out change |
|---|---:|---:|---:|---:|
| [Qwen3.5 0.8B](m2/qwen3.5-0.8b.json) | 25/25 | 1401.15 ± 7.37 | 99.12 ± 0.95 | 0 pages |
| [Qwen3 1.7B](m2/qwen3-1.7b.json) | 29/29 | 660.52 ± 8.46 | 64.37 ± 1.92 | 0 pages |
| [Qwen3 4B Instruct 2507](m2/qwen3-4b.json) | 37/37 | 262.62 ± 1.12 | 29.76 ± 0.47 | +44,400 pages |

Mean ± sample standard deviation across five warm repetitions of each workload. The 4B run coincided with 965,040 → 1,009,440 system swap-outs, about 694 MiB at 16 KiB/page. This system-wide counter cannot attribute pages to a particular process. Keep the run under the predefined inference rules and flag it for memory pressure. Before long contexts, inspect footprint and repeat under controlled memory conditions. No quality, energy, time-to-first-token or cold-load conclusions follow. Decode speed followed file size in this small sample, with architecture and quantizer differences confounded.

Rebuild the figure from the repository root with `python3 experiments/baseline/report.py > experiments/baseline/throughput.svg`. Durations and means are validated before plotting. One interrupted 0.8B transfer was resumed and all three SHA-256 values verified before timing.
