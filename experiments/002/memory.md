# Instruct-memory-v1 · 2027-01-01

One prospective memory experiment. Hypothesis: the pinned Instruct 4B
checkpoint can allocate and release a verified empty 1,024-position
context within the shared memory limits. Require eight ordered barriers,
effective runtime checks, zero worker exit, complete telemetry through
teardown and no policy stop. Record even a single extra swap-out page as
a flagged outcome. Report the cumulative delta in bytes and pages, pressure
history, child peak RSS per phase and available native KV and compute
reservations. No inference, quality, timing or admission claim follows.

Retain the [previous controls](allocation.md) including the M2 8 GB,
verified Instruct descriptor, uncached hashing, shim, F16 KV, logical
batch 512, microbatch 64, one output, four threads and seed 20270101.
Use no model prompts. The 144 MiB KV prediction remains unmeasured until
allocation evidence exists. The previous level-2 failure stands. This
protocol cannot authorize the registered two-pin preflight or generation.

## Fixed prospective stops

Use the [common memory policy](../engine/memory-policy.md), with absolute monotonic timestamps and
a 180 s deadline from before baseline through worker exit and terminal
sampling. Start only at pressure 1. Require the shared 1 s host cadence
and a forced sample before each barrier acknowledgement, including load
and release. Poll at most 100 ms apart while waiting for the next frame
or worker exit, except during synchronous probes (2 s combined limit).
Stop on unavailable, malformed, reset or changing-page-size counters,
a sample gap over 3 s, critical pressure 4, unknown pressure, or 3 s of
unbroken level 2 from first observation. Normal resets warning duration.

Count system-wide swap-out pages from the original baseline through
terminal sampling. Stop at 128 MiB growth over the trailing 10 s or
256 MiB cumulative, inclusive. For irregular sampling use the last
sample at or before the left endpoint, or baseline if none. These are
operational limits, not evidence of safety. Host activity can contribute.
No exclusion of transient events between samples.

On cancellation, malformed transport, lost telemetry, worker error or
deadline, withhold further acknowledgements, kill a live worker and
attempt a 2 s join and terminal sample. Retain the original failure
and record cleanup failures separately. Never release the slot with an
unconfirmed worker exit. No retries or relaxed thresholds. Keep raw logs
under `runs/002-instruct-memory-v1-$SHA/` including `host/`. A separate reviewed research protocol would require a stricter
64 MiB cumulative stop. Performance comparisons require zero swap growth.

## Execution

Reserve five exclusive minutes including setup. Require coordinator grant,
a clean dedicated checkout at the reviewed merged SHA and the trusted
absolute models directory. Execute exactly once.

```sh
python3 -B experiments/002/memory.py --protocol instruct-memory-v1 --models "$MODELS" --released-commit "$SHA" --mac-slot-granted
```

## Physical result · 2027-01-01

**The empty context completed with 92 MiB of flagged system swap-outs.**
This memory observation does not support proceeding to the two-pin
research preflight. The allocation sample alone exceeded the separate
64 MiB research threshold. No change to limits or previous results.

One authorized invocation of the command above at
`d93bb6f084f71911e0a9cfe3f8940b5f58727ac2` on Mac14,2, Apple M2, 8 GiB,
macOS 27.3.1 (26C91), Python 3.9.6. The [Instruct pin](candidates.lock)
and [registration](registration.json) were unchanged. Registration SHA-256
`6803b4e1ca74607c94211beb37ae53b5a657265c6d2ea1b1b702568436826b90`,
shim SHA-256
`2fbfbe0030beab51df33228087cdccae08059a8b458d704309fc70146d7a4b20`.
Apple clang 21.0.0 (clang-2100.3.34.2), llama.cpp 1.2.0, GGML 1.4.0,
`-std=c11 -O2 -Wall -Wextra -Werror -dynamiclib`.

The native log reported 37/37 layers offloaded. The 1,024 context, 512
logical batch and 64 microbatch passed the runtime checks. The Metal KV
buffer matched the prediction of 144.00 MiB. Metal and CPU compute buffers
were 13.25 and 3.25 MiB. CPU output was 0.58 MiB. The highest worker
peak RSS sample was 2,303,934,464 bytes, first observed at load.
Reservations and peak RSS cannot establish physical residency.

The [23 host samples](memory-timeline.tsv) use nanoseconds relative to
the start of the baseline probe. A named barrier replaces its forced
sample label and reports worker peak RSS before that probe. A dash means
no RSS sample. All page sizes were 16,384 bytes. All eight acknowledgements
completed. The worker joined with exit 0 before the final sample. The
parent finished with exit 0. There was no token evaluation or retry.

| Completed sample | Pressure | Cumulative pages above baseline | MiB |
| --- | ---: | ---: | ---: |
| Baseline | 1 | 0 | 0 |
| Loaded | 2 | 0 | 0 |
| Allocated | 2 | 5,332 | 83.3125 |
| Freed | 2 | 5,888 | 92 |
| After join | 1 | 5,888 | 92 |

Growth was `(3,597,052 − 3,591,164) × 16,384 = 96,468,992` bytes.
All growth fell within one trailing window. Host samples first showed
warning pressure in the poll preceding the loaded barrier. Normal pressure
was observed 149,425,208 ns later at the terminal sample. These observations
cannot identify the cause of the swap increase or the exact time of a
pressure transition.

The longest pair took 175,006,625 ns. Maximum completion gap was
1,259,196,208 ns. The 13 periodic probes began up to 104,509,541 ns
after their nominal one-second due times. The polling interval is a
requested wait bound, with additional scheduling and probe overhead.
All recorded gaps were within the three-second stop. The supervisor
enforced the deadline live. The exact deadline origin, intermediate
poll calls and join timestamp were not persisted for independent replay.
