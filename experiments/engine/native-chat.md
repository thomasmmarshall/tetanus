# Native Qwen3 CLI smoke controls

Hypothesis: the release CLI can retain conversation context across a
follow-up, clear it on request and reproduce the [three calibration
winners](../qwen3-reference/greedy-rollout.md) using decode or prefill.
Use the pinned Qwen3 1.7B Q4_K_M on physical Apple Silicon with
`cargo build --release --locked --bin tetanus`. Set `TETANUS_MODELS_DIR`
to the verified local directory. No template is inserted by replay. Chat
uses the model vocabulary and the non-thinking template. No random seed.

The equivalent installed smoke on the test Mac invokes
`/opt/homebrew/bin/tetanus` from `/private/tmp` instead of
`target/release/tetanus`. Verify the development wrapper points to the
reviewed checkout and prebuild the locked release first.

The coordinator runs the following in order under one monitored correctness
slot after review. Use a 60 s timeout per process, 180 s overall. Require
normal baseline, one-second sampling with a two-second probe budget and
maximum three-second gap. Keep one system swap baseline through teardown.
Flag all increases and report rates. Stop at 1,073,741,824 bytes cumulative,
critical pressure, warning sustained for three seconds, cancellation,
missing telemetry, invalid output or any worker failure. Preserve local
evidence and do not retry. The smoke is separate from timed comparisons.

```sh
printf 'My name is Mina. Say hello.\nWhat is my name?\n/reset\nWhat is 2 plus 3? Reply with just the number.\n/exit\n' |
  target/release/tetanus chat --context 1024 --generate 48
target/release/tetanus replay --tokens 0 --forced 74592,25 --generate 3 --warmup 0 --repeat 1 --context 1024
target/release/tetanus replay --tokens 0,74592,25 --generate 1 --warmup 0 --repeat 1 --context 1024
```

Require successful exits and no terminal escapes. Check for Mina in the
follow-up, then 5 without Mina after reset. Synthetic tests separately
check that the third prompt receives empty history and that input after
exit is ignored. Require one JSON line per replay with warmup false and
winner arrays [74592,25,576] and [576] respectively.

For a matched comparison use `--warmup 1 --repeat 1` per fresh process.
The first line is the warmup. Both passes reset the cache before timing.
Use exactly N−1 comma-separated `--forced` IDs for N draws. Omit the option
to feed back computed winners. Replay always selects over all 151,936
scores, including EOG. Each line contains `warmup`, `prefill_ns`,
`decode_ns` and `tokens` (computed winners). Monotonic prefill time runs
from prompt submission through first argmax. Decode time covers the
remaining synchronized steps through last argmax, zero for a single draw.
Verification, model loading, reset and JSON output are outside those
intervals. Flush each line before starting another pass.


## Exact token prefix reuse

The decoder skips committed token positions that match the rendered prompt
exactly and resubmits the remaining positions. Historical Qwen assistant turns
omit the empty thinking block used on the active turn, so the matching prefix
can end within the previous prompt. The final position is always submitted
to produce the next logits. The synthetic control
compares exact prefill and step inputs across matching, changed, equal-length
and reset prompts. It fails on a wrong suffix, incorrect rewind or reset, or reuse of a
winner the decoder never consumed. The error control injects a step failure
and requires a reset before the error returns. This covers controller behavior
only. Physical latency, hit rate and numerical parity remain unmeasured.

## Startup correction

The initial installed run at 584ad0e stopped before a reply after sustained
warning pressure. System swap-outs increased by 174,194,688 bytes. A separate
helper-only check reproduced an EOF during the vocabulary handshake. The
mocked socket and compilation tests never started that executable.

For the corrected build, keep the executable until its full vocabulary
handshake, hash the model in process and retain only packed embedding rows
on the host after weight upload. Check the real vocabulary startup from
the end of the opened model file. Then run the same three smoke commands
and stops on the new revision. No change to benchmark inputs or timing.

## Shared-image startup

At 5c7d403 the tiled CLI produced its first greeting but stopped on sustained
warning pressure with 47,448,064 bytes of system swap-outs. No timing was
collected. For the next revision, read the model once into tracked shared Metal
storage, hash that exact image and bind its checked tensor spans directly.
The prior source and uploaded parameters overlapped during construction.
This removes the duplicate payload without establishing the cause of the stop.

Require the same smoke controls and stops from the release binary, then the
registered four-token battery comparison. Compare the new build as a whole.
A change in speed cannot be attributed to tiling alone.

## Streaming the shared image

At 22e130a both packed kernel controls had passed on the identical shader at
feb8771. The chat greeting completed, then the smoke supervisor stopped on
three seconds of warning pressure with zero swap-out increase. No timings
were collected. Apply the [existing Darwin cache control](../../docs/prior-art.md#darwin-checkpoint-verification-cache-control--2027-01-01)
only during the CLI image read and restore the private descriptor before
the helper receives it. The test loader retains its original behaviour.
This may limit file cache pressure while the verified image is resident.
Repeat the same smoke and paired controls once with this change, starting
only at normal pressure. Report any stop. A pass cannot establish cause.

## Spaced startup control

The continuous smoke at de69a14 passed chat recall and reset. It recorded
the expected three IDs in step output but stopped on three seconds of
warning pressure at the step postflight. No swap-outs occurred. The last
prefill was unattempted and no timings were admitted.

Test whether warning pressure clears between launches. Keep the exact build,
inputs, timeouts, single monitor, cumulative limits and all previous stops.
Change only the launch schedule. Require ten seconds of monitored idle time
before each process and normal pressure at launch. Run this spaced control
once. Stop if pressure persists or any control fails. Only after all three
checks pass, launch the unchanged paired battery protocol from a normal
baseline. Cooldowns apply to the smoke only.
