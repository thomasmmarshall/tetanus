# Three greedy draws with retained KV

## Question and controls

Can the M2 Metal path feed back its own predictions at positions 1 and 2
while matching the top ID of an independent fresh-prefix F64 forward at
each of three positions? The [fixed sequence](sequence-observation.md)
shares only the initial input. Its later logits are ineligible as controls.

Use the pinned Qwen3-1.7B Q4_K_M calibration model. Verify the manifest on
the same bytes used for inference. Require the separately reviewed
[CPU oracle](greedy-oracle.md) job to have succeeded and pin its receipt
SHA-256 before dispatch. Revalidate all three prefix chains and their
digests offline before launching Metal. Do not tune on these draws.
No text template, BOS insertion, EOG handling, sampling, random seed,
development input, warmup or timing comparison.

Use one fresh 28-layer session of capacity 3, a single retained device
and absolute singleton positions 0, 1, 2. Start at ID 0. Retain F16 K/V
and F32 activations. Keep the traced layer 0 checks, all-layer KV and
retained prefix checks, guard regions and inactive tails. Wait for each
command and check status before inspecting output. Keep the immutable
source alive throughout. Copy only the current packed embedding row to
a 1,152-byte slot. Replace it only after checking completion and integrity.

## Frozen reference

The separate CPU calibration ran once on the 8 GB Apple M2 at
`4baed7bf016d8c28627f5d7d39594fc03ef09827`. All three workers and the
supervisor exited 0. Before Metal dispatch, bind the externally recorded
SHA-256 of the private receipt and verify its three traces and proofs.
A different digest invalidates this registration. The controller receives
a stop condition derived from those files. No selected ID is hardcoded.

## Decision at each position

The GPU supplies one full 151,936-entry raw F32 row. Reject any nonfinite
score. The host selects the lowest ID attaining the maximum, including
signed-zero ties. All IDs are eligible. Compute that winner before
consulting the frozen F64 winner for the corresponding fresh prefix.
On disagreement stop immediately, record position and both IDs in the
local worker log and reject the case. Never substitute an oracle ID.
Otherwise feed back the first and second selected IDs. The third draw is
recorded only. The reference independently evaluates [0], [0,a], [0,a,b]
where a and b are its first two winners.

Require three matching IDs in order, exact input reconstruction from the
candidate selections, independent re-selection from the serialized F32
rows, all five matrices of the registered shapes and a complete receipt.
For each residual at layers 0, 13 and 27, final normalization and logits
report max |d| and sqrt(sum(d²)/n), where d is the stored F32 value minus
the corresponding F64 value at the final position of that prefix, and n
is the row width. Numerical parity remains Unchecked. Three matched IDs
do not establish quality, tokenizer correctness or general generation.

## Monitoring and dispatch

Use the [correctness monitor](../engine/memory-policy.md) and the
[observation stops](sequence-observation.md) from worker baseline through
group teardown. Require normal baseline pressure, one-second sampling,
two-second probe budget and maximum three-second gap. Flag all swap
increases. Stop at 128 MiB in the trailing ten seconds or 256 MiB total,
on critical pressure, warning sustained for three seconds, missing or
invalid evidence, cancellation, timeout, worker failure or any failed
check. Keep one monitor across draws. Reserve ten exclusive minutes with
120 seconds for the prebuilt check and 420 seconds for the worker.
On cancellation signal the supervisor. Hold the slot through cleanup.

Require a phase-rollout-v1 receipt for [[1,1,1]], pool false. Capture
baseline, verified source, uploaded, three completions before integrity
checks and selection, released with arena live after immutable handles
drop, serialized after flushing the trace and dropping output rows and
final after source drop. Require the same PID, SHA and page size as the
launch and record the device ID from the receipt. Retain raw telemetry,
provenance, worker log, model outputs and comparison locally. A complete
receipt cannot override a failed process or stop.

After protected review verify exactly one ignored release selector
`inspect::joined_zero::observed_greedy_rollout`. The coordinator may run
once from a clean approved checkout with a fresh ignored destination.
No retry.

```sh
frozen_digest=d3b5925e845816ce7c2bc78ca21853099fa7889a573d513f9b2421bf883f0f89
TETANUS_MODELS_DIR="$model_directory" python3 -B experiments/qwen3-reference/greedy_rollout.py \
  --released --output-dir runs/greedy-rollout-01 \
  --receipt "$oracle_receipt" --receipt-sha256 "$frozen_digest"
```

## Physical result · 2027-01-01

The coordinator ran the registered command once at
`09844a0777a79b79afce6dc6b9ff1126fab61cbc` on an 8 GB Apple M2 with
macOS 27.3.1 (26C91). Both worker and supervisor exited 0. The
[aggregate](greedy-rollout.json) records the pinned inputs, release build,
phase counters and discrepancies for the five output matrices. No warmup
or random seed was used.

| Position | Input ID | Metal winner | F64 winner | Logit max absolute error | Logit RMS error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 74592 | 74592 | 0.000557002 | 0.000119811 |
| 1 | 74592 | 25 | 25 | 0.004212176 | 0.000700909 |
| 2 | 25 | 576 | 576 | 0.005572794 | 0.000740884 |

The worker fed its first two selections back into the same session. It
stopped after selecting 576. Independent reconstruction from all three
serialized F32 vocabulary rows matched the recorded choices and the
frozen F64 prefix winners. This establishes two feedback steps on this
calibration path. Numerical parity remains Unchecked.

All eight host probes and nine phase snapshots reported 3,603,008
swap-out pages of 16,384 bytes. The seventh host probe reported warning
pressure and the terminal probe returned to normal. Phase pressure was
at warning from upload through the final snapshot. No critical pressure
was observed. The live monitor accepted the run. Its absolute deadline
origin is unavailable for independent replay.

Worker lifetime peak footprint was 2,399,914,192 bytes. Metal allocation
was 1,104,723,968 bytes at upload and all three completions, 3,489,792
after release and 524,288 after serialization. The last footprint sample
after dropping the checkpoint was 1,362,249,288 bytes. These measurements
cannot establish residency or when individual allocations were reclaimed.
