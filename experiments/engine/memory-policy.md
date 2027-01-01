# Prospective Mac memory policy

This contract applies only to newly registered jobs that explicitly adopt it.
Keep earlier gates and decisions, including the failed four-schedule capture at
`623be9d`. Never rescore an earlier capture. The limits below are provisional
operational choices for the shared host. They establish neither safe physical
capacity nor numerical acceptance.

Before dispatch, freeze the class, exact revision and command, verified inputs,
sampling implementation, job and stage deadlines, cancellation procedure,
artifact paths and any stricter limits in the reviewed protocol. Obtain a
coordinator grant. Do not adjust limits after seeing a result.

## v1 admission and stops

Measure cumulative system swap-outs in pages with the reported page size.
A MiB is 1,048,576 bytes. Record and flag **every** increase, including
during warmup or teardown. System activity cannot identify the responsible
process. Keep per-inference before and after deltas as well as the job total.

| Class | Additional rule below the shared hard stops |
| --- | --- |
| correctness | Continue with a swap flag. Assess numerical and behavioral gates independently. |
| research | Stop at 64 MiB cumulative. Flag smaller increases. |
| performance | Stop on any increase. Exclude the comparison. |
| memory | Report swap as an outcome, including partial observations on abort. |
| production | Target zero. Report any increase as a missed target. |

All classes stop at **128 MiB over the trailing window or 256 MiB
cumulative**, including equality. Stop immediately on critical pressure,
invalid or missing telemetry, a reset counter, a changed page size, loss of
responsiveness, cancellation or a deadline. A failed job stays failed.

Use one monotonic clock in nanoseconds. Collect a normal-pressure baseline
before starting the admitted workload. Keep it through all schedules,
warmups and teardown, with a final observation after the worker tree exits.
Poll on a one-second cadence. Bound each full probe to two seconds and permit
at most three seconds between completed observations. A delayed probe does
not extend a deadline. Do not interpolate, synthesize missed observations
or reset the baseline. Record actual probe start and completion times.

For completed observation i at time t, use the latest observation j at or
before t minus ten seconds, or the initial observation if none qualifies.
Charge all increments in (j, i], including the entire interval crossing the
left boundary when sampling is irregular. Compute window bytes as
`(pages[i] - pages[j]) * page_bytes`. Substitute the initial observation
for j to compute cumulative bytes. This can conservatively include activity
just outside ten seconds.

Use the system pressure level from `kern.memorystatus_vm_pressure_level`.
Require normal (1) to start. Stop on critical (4) immediately or warning (2)
persisting for at least three seconds from the first warning observation.
A normal observation clears the warning timer. Reject other values. Record
memory-free percentages separately when required by a job. They cannot
substitute for pressure levels.

## Supervisor interface

The offline Python contract in `experiments/engine/swap_monitor.py` is
`Monitor(mode, deadline_ns)` with a lowercase class and absolute deadline.
Call `observe(monotonic_ns, page_bytes, swapouts_pages, pressure_level)`
with strictly increasing completion times. Stamp acceptance after a bounded
probe returns, never earlier than the last clock poll. Use unsigned 64-bit
integers, a positive power-of-two page size and a positive deadline. The
return value is cumulative bytes.
Poll `check_time(monotonic_ns)` after baseline between observations, including while waiting
for a probe. Reject time reversal. Equality at the job deadline stops.
A policy violation raises `ValueError` and latches the stop.

The caller owns collection, probe deadlines, scheduling, cancellation and
teardown. Persist each raw observation before evaluating it. Retain the
trigger, worker status, stop reason and terminal telemetry errors together.
On abort, prevent new work, terminate the supervised group, reap the child,
and take a bounded final snapshot even after a latched stop. Keep the slot
exclusive until cleanup is confirmed. Missing final evidence invalidates
success. Raw logs stay local. No sampler or policy evaluation grants a run.

## Opt-in v2 swap policy

Register v2 explicitly before launching a job. Use `Monitor(mode, deadline_ns, policy="v2")`. The default remains v1, and earlier jobs keep their registered policy.

V2 stops all classes when cumulative system swap-outs since baseline reach
1,073,741,824 bytes (1 GiB), inclusive, across the entire job. This replaces
the v1 rolling, cumulative, research and performance swap limits for v2 jobs.
Every increase remains flagged against the zero-swap goal. A completed
performance job with any increase is a swapped performance observation and
cannot substantiate a zero-swap performance claim. Record the class and policy
separately. The pressure, time, integrity, cancellation and teardown rules
above still apply.

## Sequence phase observations

For the three-position E10 diagnostic only, supplement periodic host samples
with local `phase-v1` records. Keep the original observation separate from
a later pool intervention. These observations are non-atomic and may affect
the workload. A structural pass cannot authorize a job or supersede a stop.

`experiments/engine/phase_v1.py` exposes `validate(raw: bytes)` returning
`(header, rows)` or raising `ValueError`. Use UTF-8 JSON Lines with one
object per line and a final LF. Reject CR, blank lines, duplicate keys,
unknown fields, nonfinite numbers and incomplete streams. Integers are
unsigned 64-bit values, excluding booleans.

The header contains exactly `schema` ("phase-v1"), `commit` (40 lowercase
hex digits), positive `pid`, `registry_id` and `page_bytes`, `schedules`
(`[[3],[1,1,1],[1,2],[2,1]]`) and boolean `pool`. Bind identity and the
registered pool choice against independent launch provenance.

Each row contains exactly the following fields.

- `seq` counts from zero without gaps. Monotonic `begin_ns` and `end_ns`
  bound the sample. Adjacent intervals cannot overlap. Equality is allowed.
- `phase` and zero-based `schedule` identify the boundary. Global rows use
  null for schedule. Only `completed` has a non-null `chunk_end`, the
  cumulative number of valid positions in this schedule.
- `phys_footprint_bytes` and `lifetime_max_phys_footprint_bytes` come from
  one worker process usage snapshot. The peak cannot decrease or fall
  below current footprint.
- `pressure_level` (1, 2 or 4) and nondecreasing `swapouts_pages` describe
  the system. Report phase observations to the supervisor. A critical
  observation must stop work even between periodic samples.
- `metal_current_allocated_bytes` describes resource allocation on the same
  Metal device. Never add it to process footprint, infer residency from it
  or interpret lifetime peak differences as phase allocation.

Emit global `baseline` after acquiring the device and before loading the
model, then `verified_source`. For each schedule in order emit:

1. `uploaded` after the arena and immutable uploads.
2. `completed` after each successful wait and status check, before dropping
   the command handle.
3. `released` when execution returns the live arena and local immutable
   handles have dropped.
4. Only with `pool=true`, `drained` after copying rows and exiting the
   explicit schedule pool, before serialization.
5. `serialized` after flushing and dropping the owned rows.

Emit global `final` after dropping the checkpoint. Keep partial records on
failure. The offline validator checks complete structure, while the live
supervisor enforces operational limits independently.
