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
