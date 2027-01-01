# E00 · Identical controls failed latency calibration

On 2027-01-01, the physical M2 completed all 240 requests. **Keep latency comparisons blocked.** The pp512 interval crossed the registered lower limit of 1/1.10 ≈ 0.909091. Both workloads must pass the [decision rule](protocol.md#decision).

| Workload | Geometric mean A/B | Bootstrap limits | Median | Empirical p95 | Pairs ≥ 1.10 | Decision |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| pp512 | 0.977176 | 0.906989–1.041898 | 1.000821 | 1.131916 | 1/10 | Fail |
| tg128 | 1.008931 | 0.982344–1.038031 | 1.012296 | 1.117715 | 1/10 | Pass |

The [40 arm aggregates](arms.csv) follow execution order. Each process ran one excluded warmup and five measured requests. Divide the arithmetic mean of A by that of B within each pair. The CSV records this ratio once on the B row, even when B ran first. Across ten pairs use the exponential of the mean log ratio and the maximum for nearest-rank p95. The schedule used seed 17 per workload. Resampling ten whole pairs with replacement 10,000 times used seed 23 per workload and sorted ranks 250 and 9750. All pairs remain in the estimates.

## What changed during the run

For pp512, the first ten arm means stayed between 768 and 773 ms. Block 6 went from 773 ms in B to 808 ms in A. Blocks 7–10 all ran A then B. The rise to 2,275 ms in block 8 B favored A in blocks 7 and 8. As latency fell to 1,532 ms in block 10 B, the ratios favored B in blocks 9 and 10. Identical controls thus produced an apparent gain above 10% in block 9. A near-unit median obscures this drift.

Thermal state first changed from nominal to fair during block 3 A, while latency was still stable. It stayed fair through the slowdown, partial recovery and tg128. The 480 request boundaries included 51 nominal and 429 fair observations, all with normal pressure. The native and enclosing system swap-out counters both stayed at 3,581,836 pages of 16,384 bytes throughout. Never add the overlapping deltas. Each arm's thermal counts, swap deltas and maximum process high-water RSS and physical footprint include the warmup. No interruptions or flagged requests occurred.

These boundary samples cannot identify a cause. Another team reported a branch retirement with a pre-push reference check during the reserved window. Its overlap with measurement is uncertain. No causal inference or exclusion follows. The registered gate caught the instability. A new series requires separate registration. No retry, energy measurement, engine comparison or output parity claim follows from this run.

## Reproduction record

The coordinator ran the [supervisor](collection.md#supervised-run) once at `d4d20506af1a115dcd109a1f6cb0e84f5f0bcbbe` on an Apple M2 with 8 GiB, macOS 27.3.1, AC power, low power mode off and Python 3.14.2. Both arms used the same [E01 workload and model manifest](../e01/replay.json), Qwen3 1.7B Q4_K_M revision `daeb8e2d528a760970442092f6bf1e55c3b659eb`. Each process launch verified 1,282,439,264 bytes against SHA-256 `d2387ca2dbfee2ffabce7120d3770dadca0b293052bc2f0e138fdc940d9bc7b5`.

All 40 builds used llama.cpp 13368 at `7b923e60af99239b876f33c192b736623ab573cf`, llama 1.2.0, GGML 1.4.0 and Apple Clang 21.0.0 with `-std=c11 -O2 -Wall -Wextra -Werror -fobjc-arc -framework Foundation`, GGML includes and library flags, and libllama.dylib. The adapter SHA-256 was `696a8bf0bbbbf6aef722540ab92e0ba59e1326e0fb3bf4a456f15f0a27d4c56d` throughout. All 240 receipts matched the [control settings](../e01/readiness.md), including four threads, Metal placement, F16 KV, flash attention and effective batch sizes.

Offline, [collect.py](collect.py) reproduced the local CSV byte for byte and [calibrate.py analyze](calibrate.py) reproduced the parsed JSON exactly. Use arm_means_ns and block_ratios from that JSON in schedule order. Count thermal_before and thermal_after in environment.jsonl, subtract before from after in each swap bracket and take the maximum of each peak field in requests.jsonl. All individual deltas were zero. Raw request logs, traces and receipts stay local.
