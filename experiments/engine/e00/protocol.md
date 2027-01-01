# E00 · Identical-control calibration

Schedule, supervision and analysis are ready for a separately authorized run. No model runs, timing results or energy evidence. The [engine protocol](../protocol.md) governs release and replication.

## Hypothesis and controls

Session geometric means for identical warm llama.cpp controls should be consistent with equal latency and bound apparent improvement below 10% in either direction for each fixed workload. Use the same verified Qwen3 1.7B model, build, flags, E01 replay digest, cache policy, logits and effective placement in A and B. Keep this calibration separate from development and sealed cases.

From the repository root run `python3 -B experiments/engine/e00/calibrate.py schedule` to emit a blank CSV. In each workload shuffle five AB and five BA pairs with Python Random seed 17, resetting the generator per workload. Run pp512 then tg128. Each arm is a fresh process with request 0 as an excluded warmup and requests 1–5 measured. Preserve row order across a single uninterrupted host session. Reject any decrease in cumulative swap counters, including between workloads. Record integer wall nanoseconds for the full synchronized request, cumulative system swap-out pages before and after every request including warmups, pressure (normal or elevated) and status (ok only for complete, correct execution). Keep the original failed record locally on any stop.

The [offline collector](collection.md) validates arm files. The [supervisor](collection.md#supervised-run) uses the same per-arm validation rules before launching the next arm. It records the commit, hardware, OS, Python version, model revision, build flags, page size, thermal state, peak footprint, interruptions and replay receipts alongside the CSV. Stop immediately on critical pressure, thermal warning, interruption, numerical mismatch, fallback, incomplete execution or invalid telemetry. Otherwise stop at 240 requests. Do not extend based on speed.

## Decision

Run `python3 -B experiments/engine/e00/calibrate.py analyze < local.csv` on a complete series. The calculator validates row order and counters. The collector checks E01 receipts and status against the registered contract. Preserve the JSON, CSV and run metadata together locally. Review aggregates before publication.

Within each block divide mean A duration by mean B duration. Values above one favour B. Report all ten ratios, their median, nearest-rank p95 (maximum at n = 10), count at least 1.10 and exp(mean(log ratio)). Resample ten whole pairs with replacement 10,000 times using Python Random.choices with seed 23 per workload. Use sorted geometric means at one-based ranks 250 and 9750 as percentile limits L and H.

Require 1/1.10 < L ≤ 1 ≤ H < 1.10. This screens for bias and imprecision under identical controls. It does not estimate statistical power under a real treatment. Report every positive swap delta and elevated-pressure request, with clean blocks identified separately. Retain all pairs in the estimate. Any flag blocks readiness for that workload. Both workloads must pass before comparisons. On failure investigate and register a separate series.

## Meter prerequisites

Before any energy comparison, record the meter boundary, sample interval, clock offset and drift against host monotonic time, battery state and screen settings. Test idle and known-duration windows, inspect missing samples and bound edge uncertainty. Freeze the integration window and uncertainty criterion in a meter-specific protocol before collection. Missing or unreliable coverage blocks energy claims. The latency calculator cannot approve energy comparisons.

Synthetic tests run with `python3 -B experiments/engine/e00/test_calibrate.py`. They cover equal controls, bias, noise, warmup exclusion, swap flags, pressure and malformed series. No physical slot is requested by this change.
