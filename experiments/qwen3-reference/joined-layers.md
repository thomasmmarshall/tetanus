# One position across all 28 layers

Hypothesis. A single tracked serial Metal submission can evaluate the pinned
Qwen3-1.7B Q4_K_M block stack and vocabulary projection while preserving
arena guards and inactive capacity. This is a correctness diagnostic on
the calibration ID 0, absolute position zero. No BOS, template, warmup,
generation, RNG, timing, development data or sealed rows.

Before any model work verify the hashes and shapes of the [archived CPU
capture](results.md) and paired F64 calibration receipt. Replay the archived
comparison. Use the same model manifest and verify resident bytes before
dispatch. Require the pinned descriptor and checked weight roles. Use a
fresh [three-slot layout](../engine/forward/layer-layout.md) with traced K,
one active token, 0xa5 guard bytes and 0xff initial floating outputs and
cache. Release the copied staging array after upload. Retain immutable
weights, arena and pipelines through successful completion. Reject changed
guards, altered inactive KV or retained output tails and missing or nonfinite
readback. Copy only residuals 0, 13, 27, final norm and raw full logits
(640,512 bytes). Do not reuse a failed session.

Compare the four 2048-wide rows and all 151936 logits separately against
the archived CPU and independent F64 controls. Use the decimal trace values
as in the original receipt. Report maximum absolute error and
`sqrt(sum((candidate - reference)^2) / count)` per row, plus top logit
indices. Cross-backend numerical parity remains Unchecked. No tolerance is
derived from this capture. One position cannot validate nonzero rotation,
attention scoring over history, sustained memory use or throughput.

After coordinator admission on a physical Apple Silicon Mac, use the
locked release test through the supervisor below. Use a clean checkout
and a new ignored output directory. Record device, commit, OS, build
options, archive digests and system memory telemetry. Stop at first failed
check, command failure, missing probe, any swap-out increase or less than
10% free at either worker boundary. No automatic retry. Keep traces local.

```sh
TETANUS_MODELS_DIR="$model_directory" python3 -B experiments/qwen3-reference/all_layers.py \
  --released --output-dir runs/all-layers-01 --cpu "$cpu_trace" \
  --reference "$calibration_trace" --reference-verification "$calibration_verification"
```
