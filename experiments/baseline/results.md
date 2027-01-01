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

## US extension · 2027-01-01

[Extension protocol](us-protocol.md) · [Model lock](../baseline-models.lock) · Tetanus 5dffbed, same host, release profile, AC power, llama.cpp build and default synthetic token stream as above. Every file passed size and SHA-256 verification before timing. No thermal or pressure cutoff fired. The figure combines five warm workloads from two sessions. These measure [synthetic token steps](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/tools/llama-bench/llama-bench.cpp#L2048-L2097). The same text can require different token counts across models.

| Model and raw samples | Eligible layers offloaded | Prompt tokens/s | Decode tokens/s | System swap-out change |
|---|---:|---:|---:|---:|
| [Granite 4.1 3B](m2/granite-4.1-3b.json) | 41/41 | 284.40 ± 3.25 | 31.53 ± 0.48 | 0 pages |
| [Gemma 4 E2B](m2/gemma-4-e2b.json) | 36/36 | 934.57 ± 212.48 | 40.96 ± 0.78 | +8,112 pages |

Granite completed in 34.012 s. Gemma completed in 24.568 s, with prompt samples ranging from 667 to 1,158 tokens/s. Its file is larger, yet decode was faster. [Gemma's embedding lookups](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/src/models/gemma4.cpp#L161-L202) use selected rows on the host. Layer offload counts do not imply every operation executes on GPU. System swap-outs rose from 1,009,440 to 1,017,552 during Gemma, about 127 MiB.

### Muse completed four CPU decode steps slowly

[Muse Glimmer sample](m2/muse-glimmer-30b.json) · 0/53 layers offloaded. Four synthetic steps took 84.304 s inside the benchmark (0.0474 tokens/s, about 21 s per token), or 96.388 s with startup and monitoring. Swap-outs rose from 1,017,552 to 1,031,148 (+13,596 pages, about 212 MiB). This met the capacity probe's completion criterion but makes interactive use impractical here.

The pinned Unsloth filename specifies UD-IQ2_XXS. The GGUF file-type field reports Q4_K Medium, while loader diagnostics show mixed tensor types including 104 IQ2_XXS and 104 IQ2_S tensors. We preserve the original JSON and identify this file by its digest. The [Muse loader](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/src/models/muse-glimmer.cpp#L20-L47) marks no tensors for special lazy row loading. The flag alone does not confer this behavior. File-backed reads can recur without swap-out activity. SHA verification can warm caches, so the no-warmup run cannot establish physical cold SSD performance.
