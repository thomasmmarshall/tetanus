# Sequential native replay gates

For each isolated change, compare the candidate with the immediately
preceding merged release using the [battery protocol](../cli-pair.md).
Use two Tetanus executables. In the battery runner change the llama label
to base throughout and pass `replay` instead of a model path as its first
argument. No other runner changes. On the physical 8 GB M2 use the pinned
Qwen3 1.7B, same release flags, context 1024, 16 prompt IDs, 15 forced
steps, 12 fresh pairs of processes, random order, excluded warmups and
one cumulative v2 monitor. Stop on the existing safety or validation
conditions. Require all 192 paired selections to agree. Use primary total
base/candidate ratio above 1 with two-sided sign p < .05, and lower median
target-stage time. These are individual development gates without a family
error correction. Stop the sequence if a stage cannot pass. No inference
about conversation quality or new head-to-head llama.cpp speed.

## 1. Q4_K paired decode

Hypothesis: compute two rows per SIMD group to reuse activation loads
and the input sum for minimum correction. Retain the previous scalar
path for odd row counts and unsupported SIMD widths. Target decode.
Check paired and odd synthetic fixtures against the independent scalar
reference before timing.

[All pairs](gate1.csv) on macOS-27.3.1-arm64-arm-64bit-Mach-O, battery. Baseline commit
`d4505c838b049e3f102a29a243a9d97d81e10742`. Tested candidate tree `274f6b0b76f887ecaa5cc07cf20fb23a063157e0`
before adding results. Release hashes (base then candidate) were
`296a75cb9ae7f156a2b38b185b322d2577aa59e5ee98a6c993698cd5006dd072` and `8c3048a27f2497313593232b163b353e58d21d001a46dc5709d143b96cdfe903`.

| Build | Median prompt ms | Median 15-step decode ms | Median total ms | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| base | 148.209 | 475.181 | 622.819 | 31.57 |
| tetanus | 147.588 | 436.137 | 583.351 | 34.39 |

Candidate won 12/12. Median paired base/candidate latency ratio
1.07130, 96.14% interval [1.03150, 1.07421],
two-sided sign p = 0.00048828. 192/192 winners agreed. System swap-out
increase across the job was 0 bytes. Only this short workload is covered.
