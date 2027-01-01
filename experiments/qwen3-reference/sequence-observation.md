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

## Physical result · 2027-01-01

One coordinator invocation at `2ddc6eb9e31ff64e216d5f38d398f9bd945ab67d`
on an 8 GB Apple M2 running macOS 27.3.1 (26C91) completed with worker
and supervisor exit 0. The [aggregate](sequence-observation.json) includes
the pinned build, model and archive digests and all five comparison metrics
per position. The worker used one fresh KV session per schedule. No seed,
warmup or explicit autorelease pool was used.

All 480,384 F32 values per schedule matched the single three-token chunk
bit for bit. For each output row of width n and difference d between stored
Metal and reference values, report max |d| and sqrt(sum(d²)/n).

| Position | Input | Top ID in both | Logit max absolute error | Logit RMS error |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 74592 | 0.000557002 | 0.000119811 |
| 1 | 42 | 16 | 0.003656947 | 0.000855630 |
| 2 | 42 | 0 | 0.002824366 | 0.000606378 |

The inputs were fixed. The second input differs from the first winning
ID, so this run cannot validate feeding predictions back into the model.
Agreement at the maximum leaves numerical parity Unchecked.

All nine host pairs and 23 phase observations reported 3,597,052 swap-out
pages of 16,384 bytes each. Every schedule delta and the trailing-window
maximum were zero. The seventh host pair reported warning pressure and
the next returned to normal within 1.08 s. Four phase samples from first
upload through first serialization also showed warning. No critical sample
occurred. The live monitor accepted the run. The absolute deadline was
not archived for independent replay.

| Schedule | Metal uploaded (B) | Metal released (B) | Metal serialized (B) | Worker footprint serialized (B) |
| --- | ---: | ---: | ---: | ---: |
| 3 | 1,104,723,968 | 3,620,864 | 655,360 | 1,328,252,488 |
| 1+1+1 | 1,104,723,968 | 3,620,864 | 655,360 | 1,327,646,352 |
| 1+2 | 1,104,723,968 | 3,620,864 | 655,360 | 1,327,695,456 |
| 2+1 | 1,104,986,112 | 3,883,008 | 917,504 | 1,328,039,520 |

Verified-source footprint was 1,286,899,032 B and Metal allocation was
65,536 B. Worker lifetime peak reached 2,432,239,920 B at the third
upload. The final sample after dropping the checkpoint still showed
1,328,039,520 B. An immediate sample cannot determine when the system
reclaims memory. Device allocation fell by 1,101,103,104 B at each
release and another 2,965,504 B by serialization. These boundaries give
no evidence of an entire previous upload accumulating per schedule.
They do not establish deallocation of individual objects or explain
the earlier failed run. No pool intervention is indicated by this result.
