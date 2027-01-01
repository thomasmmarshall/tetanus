# Synthetic held-out activation selection

## Protocol

Hypothesis. A same-width mask ranked by mean absolute activation preserves the downstream output better than squared weight magnitude on held-out rows with a matching activity pattern. A shifted activity pattern should reverse the ordering. This is a planted control for the ranking and evaluation path.

The synthetic projection maps five inputs to four output coordinates. Every gate row selects the first input, fixed at one. Up row i selects input i+1, using zero-based coordinates. The output projection has diagonal (6, 5, 2, 1). Each gate and up row has unit squared norm, so the magnitude scores are 2 plus the squared diagonal entries. The four variable input coordinates in the calibration rows are (1, −2, 5, −6) and (−1, 2, −5, 6). Activation scores are the columnwise means of the absolute post-SwiGLU products, equivalent here to multiplying each absolute input mean by SiLU(1). Both masks retain two channels, with the existing planner's tie rule. Freeze both masks before evaluating either held-out set.

The matched held-out variable input coordinates are (1, 1, −7, −8) and (−1, −1, 7, 8). The shifted held-out rows are (7, −8, 1, −1) and (−7, 8, −1, 1). The rows produce post-SwiGLU activations a by multiplying each variable input coordinate by SiLU(1). For mask m, the squared error is Σᵢ (dᵢaᵢ(1−mᵢ))², summed over each set. Compare against direct dense and masked projection outputs. Report residuals divided by SiLU(1)² so the planted integer controls can be checked within an absolute 1e−9. The all-kept control must have zero error on both sets. Stop if planner widths or coordinates disagree with the planted scores, or if the residual formula and direct projection disagree. Record both set results even if one ranking loses. These fixed rows are synthetic development fixtures. There are no random seeds, model revisions, sealed examples or hardware measurements.

## Results

| Held-out set | All kept | Magnitude, retain 0 and 1 | Activation, retain 2 and 3 |
| --- | ---: | ---: | ---: |
| Matched | 0 | 520 | 122 |
| Shifted | 0 | 10 | 6728 |

Values are summed squared residuals divided by SiLU(1)². Direct residuals matched the independent per-coordinate formula. The ranking advantage reversed on the shifted rows as planted. This fixture validates the planner and the comparison under explicit activity patterns. It supplies no estimate of generalization to unseen distributions.

The test is `synthetic_activation_and_magnitude_masks_on_held_out_inputs` in [mask_plan.rs](mask_plan.rs). Reproduce with `scripts/check`, which compiles its test binary with Rust 2024 and warnings denied. The result was reproduced with Rust 1.101.0 on Apple M2 in the default unoptimized test build.
