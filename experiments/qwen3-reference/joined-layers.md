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

## Physical calibration · 2027-01-01

The 28-layer Metal worker completed once at
`13592eba372c977f2d39884d32d27478945fcc78` on an 8 GiB Apple M2 running
macOS 27.3.1 (26C91). All required guard and readback checks passed.
Metal, archived CPU and independent F64 ranked token 74592 first among
151936 raw logits. **Numerical parity remains Unchecked.**

| Row | Metal vs CPU max | Metal vs CPU RMS | Metal vs F64 max | Metal vs F64 RMS |
|---|---:|---:|---:|---:|
| Residual 0 | 0.0000126 | 0.00000392501 | 0.000286534 | 0.0000556508 |
| Residual 13 | 0.0204 | 0.000526042 | 0.100077 | 0.00266122 |
| Residual 27 | 0.0596 | 0.00171776 | 0.0442827 | 0.00190896 |
| Final norm | 0.000874 | 0.0000463369 | 0.000815145 | 0.0000710784 |
| Raw logits | 0.000347 | 0.0000861960 | 0.000556999 | 0.000119811 |

The [aggregate record](layer-aggregates.json) includes all 15 comparisons,
archive and worker hashes, build flags, checkpoint revision and memory
observations. The decimal trace convention above accounts for the small
difference from the first-block report, which restored F32 before taking
differences. A shared top index at one position gives no bound on errors
for other prompts.

System swap-outs stayed at 3,586,336 pages of 16 KiB. Free memory changed
from 58% to 54%. These snapshots do not measure peak residency or attribute
the change to the worker. No timing or generation result was collected.
