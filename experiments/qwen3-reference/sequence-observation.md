# Observing the full sequence across resource lifetimes

This is a new correctness diagnostic. At `623be9d` the [earlier sequence](full-sequence.md)
failed its zero-swap gate. Leave that decision and its missing comparison
unchanged. Never feed the old trace to this supervisor.

## Registered controls

Hypothesis. The pinned 28-layer Metal path preserves the five active
matrices exactly across partitions when measured under the prospective
[Mac memory policy](../engine/memory-policy.md). Observe whether device
allocation and current worker footprint return toward the verified-source
levels between fresh schedules. Neither metric identifies the cause of
system swap. There is no allocation threshold for declaring a leak.

Keep the Qwen3-1.7B Q4_K_M manifest, calibration IDs [0,42,42], positions
0–2, locked release profile and F32 activations with F16 KV. Run [3],
[1,1,1], [1,2], [2,1] in that order with independent caches, the same
prefix, tail and layout checks, and the same archived calibration F64
digests. No explicit autorelease pool, persistent weight sharing across
schedules, generation, warmup, random seed, timing or development rows.
One device stays live for sampling. Any change to pooling or reuse needs
a separate protocol and grant.

Require bit-identical F32 rows within Metal for residuals 0, 13 and 27,
final norm and all raw logits at every position. Report maximum absolute
difference, RMS and top logit indices against the F64 archive as specified
by the [comparator](layer-sequence-compare.md). Numerical parity stays
Unchecked. No tolerance fitting.

## Monitoring and stops

Reserve ten exclusive minutes. Verify the pinned archives, executable and
clean commit. Bound the prebuilt check at 120 seconds and worker at 420.
Start one cumulative system monitor immediately before worker launch.
Require normal pressure (1). Use completed monotonic timestamps and one
second cadence, a two-second aggregate probe deadline and at most three
seconds between samples. Abort on critical pressure (4) immediately, on
warning (2) sustained for at least three seconds, missing or invalid data,
counter reset, page size change, missed deadline, cancellation, failed
binding or execution, cache, prefix, guard, shape, nonfinite or partition
failure. Normal pressure resets the warning interval.

Flag every swap increase. Compute bytes as the cumulative page difference
times the fixed page size. Abort at or above 256 MiB since baseline or
128 MiB over the trailing ten seconds. For the latter use the last sample
at or before the left endpoint, otherwise baseline. Keep the whole
straddling interval. Do not interpolate. Below both limits a swap flag
remains visible even if correctness checks pass. No performance claim.

Preserve raw probe data before decisions. On failure retain partial rows,
terminate the worker group where applicable and collect terminal telemetry
after teardown even on abort. Do not reset the monitor between schedules.
Only compare a fully validated, successful run. Do not retry or release the
slot until cleanup is confirmed.

## Phase evidence

Require a matching PID, commit and page size, a positive device registry ID,
the four registered schedules and
`pool=false` in the phase-v1 log. Collect baseline and verified source,
then four upload, eight completion, four release and four serialization
observations in schedule order. Record final after checkpoint drop. At
completion the command is still live. At release the arena is live after
local immutable handles drop. At serialization the returned rows have
been written, flushed and dropped. There is no drained phase.

Report endpoint changes in current process footprint and Metal allocated
bytes separately, and absolute lifetime peak footprint. Do not sum those
metrics or label the lifetime peak as a phase allocation. The explicit
[ledger](../engine/forward/all-layer-sequence-bytes.md) does not bound
allocator, driver or autorelease retention. Stop on a critical phase
observation even between host polls. System swap windows use the ordered
host series, separate from the phase stream. Report per-schedule page
deltas from the previous serialization (verified source for the first)
through serialization, flagging any increase. Phase timestamps have their
own epoch. Do not join them to host timestamps.

## Dispatch

After protected review and coordinator grant, use one fresh ignored output
directory. Keep traces and raw diagnostics local. Record the exact commit,
command, host, build flags, digests, any swap increase and the first stop.
Check the optimized binary lists exactly one test for
`inspect::joined_zero::observed_layer_sequence` before requesting dispatch.
For cancellation signal the supervisor with SIGTERM. It stops the active
child group and reaps its leader before the final worker probe. Preserve
`provenance.json`, `resources.json`, `host/`, `phases.jsonl`, `worker.log`,
`metal.json` and `comparison.json` when available. A stopped worker may
leave incomplete files.

```sh
TETANUS_MODELS_DIR="$model_directory" python3 -B experiments/qwen3-reference/sequence_observation.py \
  --released --output-dir runs/sequence-observation-01 --reference "$calibration_trace" \
  --reference-verification "$calibration_verification"
```
