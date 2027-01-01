# E00 · Collecting arm records and qualifying a meter

The [paired decision](protocol.md) still applies. This is an offline collector. It reads trusted local artifacts and never launches an inference process. A passing synthetic run gives no evidence about the physical M2.

## Input and failure policy

Use an empty run directory for one uninterrupted series. Only the 40 scheduled arm directories are allowed at its top level. Keep additional metadata in files. Keep the runner commit, binary hashes, build options, Python and OS versions, chip, power settings, manifest verification log, page size and raw diagnostics there. Run the same verified E01 adapter separately for each scheduled arm, in order, with six fresh-context requests per process. A supervisor must enforce live stopping and capture environment boundaries. Verify hashes before model use. Keep failed and partial series locally. Never backfill missing telemetry or relabel synthetic data as observed.

Under the root use one directory per arm named `WORKLOAD-BLOCK-ARM`, for example `pp512-1-A`. Schedule order comes from [calibrate.py](calibrate.py), not directory listing order. Each arm needs:

- `requests.jsonl` with six rows in request order. Each has workload, integer request (0–5), positive synchronized wall elapsed_ns, cumulative swap_before_pages and swap_after_pages, page_size, process high-water peak_rss_bytes, current phys_footprint_bytes, process high-water peak_phys_footprint_bytes and status. Reject anything except ok. RSS is not physical footprint.
- `receipt-0.json` through `receipt-5.json` with the exact [E01](../e01/protocol.md) expanded record and llama.cpp control settings, both workload maps projected to the scheduled workload. Check every request, including the warmup.
- `environment.jsonl` with six matching workload and request rows. Each has process_id, before_ns and after_ns on a common host monotonic clock bracketing the request, pressure_before and pressure_after (normal or elevated), thermal_before and thermal_after (nominal or fair) and interrupted (false). Use the inference child PID. Reject PID reuse conservatively. Retain the raw edge samples.

Stop at the first failed request, critical pressure, serious or critical thermal state, missing probe or interrupted process. The E01 launcher also stops on elevated pressure. The collector preserves elevated-pressure flags when present and rejects all interrupted arms. The collector rejects incomplete records retrospectively. It cannot establish that a live stop was enforced. Never use a sum of isolated kernel times for elapsed_ns. A supervisor and verified boundary instrumentation are prerequisites for release.

Run `python3 -B experiments/engine/e00/collect.py RUN_ROOT > local.csv` from the checkout and require exit zero. Run `python3 -B experiments/engine/e00/calibrate.py analyze < local.csv` to report flags, paired ratios and the decision. The collector validates all 240 records before writing any CSV. Use a new output path. Keep raw receipts and telemetry local.

## Meter qualification before energy comparisons

Hypothesis: an integrating whole-system AC input meter can bound uncertainty in a sustained window tightly enough to distinguish a 10% energy change. Record meter model, calibration date, rated uncertainty over the observed range, integration semantics, time resolution, cumulative energy resolution, upper input power bound P and host clock mapping before any run. Use a stable battery state, fixed display, adapters and peripherals. No subtraction of idle power from the primary endpoint.

1. Register the meter and its documented limits first. Record bracketing host timestamps for each clock query before and after collection. Map meter time to host monotonic time by linear interpolation. Include maximum half round-trip, timestamp quantization and an independently justified residual drift bound in the per-edge time uncertainty d. If no drift bound exists, withhold energy.
2. Freeze a window W of at least 100 native meter intervals before the first series. Run three alternating pairs of idle and known-duration steady load windows of length W. Log cumulative joules at both boundaries, all samples and actual host durations. Do not execute these controls until an exact load command, duration, meter settings and slot have been approved.
3. Require uninterrupted samples, no meter reset or saturation, constant power source and each measured duration within 2d of the corresponding host interval. Reject a missing endpoint or unbounded battery contribution. Let h be the maximum sample interval and q the cumulative register resolution in joules. For the difference E in readings charge a conservative absolute uncertainty U = rated energy error over the window + 2q + 2P(h + d), with times in seconds and P in watts. Include any additional calibration or battery uncertainty. Do not double count an error already included by the instrument specification.
4. Require E positive and U/E at most 0.02 in every window. For two equal readings the worst-case ratio from this bound is 1.02/0.98, less than 1.10. This is an instrumentation screen only. Report the spread of the three idle and three load rates separately and retain the paired uncertainty analysis for model comparisons. Stop after six windows or the first failure. Block energy claims on failure. Register a new series before changing W.

No specific meter or load is selected. There is no energy collection command or result in this milestone.
