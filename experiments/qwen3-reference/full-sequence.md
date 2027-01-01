# Three positions through all 28 layers

Hypothesis. The [one-position stack](joined-layers.md) preserves active
outputs when the calibration prefix [0,42,42] is split across calls.
Compare [3] to [1,1,1], [1,2] and [2,1] in that order. Start each with
a fresh capacity-three arena and empty per-layer KV. Evaluate absolute
positions 0,1,2 without template, BOS, padding, warmup or generation.
Use the pinned Qwen3-1.7B Q4_K_M image. No RNG or held-out data.

Require the checked bindings and guard regions from the single-position
control. Upload distinct embedding rows 0 and 42 once per schedule. Check
retained prefixes before reuse, inactive tails and same-source layer-zero
cache rounding. Keep a prefix copy only through the next chunk's checks.
Drop it before making a replacement or copying the five final matrices.
Write those matrices row by row, then release them before the next schedule.

Require bitwise F32 equality across all split schedules, including zero
signs, for residuals 0, 13 and 27, final norm and all raw logits at each
position. Verify the archived CPU F64 calibration and verification hashes
before dispatch. For each row report maximum absolute difference and
`sqrt(sum((Metal - F64)^2)/width)`, plus the top token for each logits row.
No threshold is set for cross-backend differences. Report parity as
Unchecked. Repeated tokens share embeddings but have distinct histories.
This diagnostic cannot establish generation quality, memory peaks or speed.

After coordinator admission on a physical Apple Silicon Mac, invoke the
locked release worker once in a clean checkout. Record the device, OS,
build, manifest and telemetry. Stop on a pin, dispatch, shape, guard,
finite-value, rounding or partition failure, missing telemetry, swap-out
increase or less than 10% free at a worker boundary. The two memory
snapshots bracket all four schedules together. No retry. Keep traces local.

```sh
TETANUS_MODELS_DIR="$model_directory" python3 -B experiments/qwen3-reference/layer_sequence.py \
  --released --output-dir runs/layer-sequence-01 --reference "$calibration_trace" \
  --reference-verification "$calibration_verification"
```

## Admission limits for this job

Reserve ten exclusive minutes. Use the supervised revision with a 120-second
prebuilt executable check and a 420-second worker ceiling. On timeout or
cancellation terminate the process group and verify cleanup before releasing
the machine, even if this extends the reservation. Check telemetry before
and after the worker, without sampling between schedules. Preserve worker
status alongside any telemetry error. These limits apply only to this job.
The [allocation ledger](../engine/forward/all-layer-sequence-bytes.md) covers
explicit buffers per schedule. It does not bound driver or autorelease
retention across calls.

## Physical stop · 2027-01-01

**The run failed the swap gate.** On the 8 GiB Apple M2 with macOS
27.3.1 (26C91), the supervisor exited 1 after system swap-outs rose from
3,586,540 to 3,591,164 pages. The increase was 4,624 × 16,384 bytes =
75,759,616 bytes (72.25 MiB). Free memory at the worker boundaries changed
from 56% to 52%. Both snapshots cleared the free-memory floor. That does
not override the independent swap stop.

At commit `623be9d73f56534c1e4197a1f60fbbc23a3a7318` the single
`inspect::joined_zero::pinned_layer_sequence` worker test finished with
exit 0. An offline structural audit found all four schedule records and
60 finite rows of the expected widths, including all three logits rows
per schedule. The [stop record](sequence-stop.json) preserves both exit
statuses, the memory endpoints, build and model provenance, trace digest
and deadlines. Raw files remain local.

The supervisor stopped before writing a comparison. Neither partition
equality nor agreement with the F64 control was evaluated. No retry was
performed. The system counters do not identify the process, schedule or
allocation responsible. Explicit per-schedule buffer lifetimes do not
measure driver residency. A future diagnostic would need separate phase
observations around uploads, completion and resource release before
attributing the increase.
