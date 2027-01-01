# Phase 2B · Structured SwiGLU masks

**Protocol draft · No model runs.** This stage starts with a synthetic check of mask semantics. It prepares a masked comparison with an optional later compaction stage. See the [prior-art search](../../docs/prior-art.md#phase-2b-structured-swiglu-masks--2027-01-01).

## Hypothesis and entry gate

A differential ranking can remove MLP channels that support closed-book recall while preserving evidence-grounded policy decisions better than equally wide random, magnitude and activation masks. If all controls behave alike, this study has no evidence for selective removal. A fitted mask may encode properties of its calibration data.

Start with Qwen3.5-0.8B as a cheap text-only smoke test for instrumentation and graph handling, then use Qwen3-4B-Instruct-2507 as the Study 001 comparison. The 0.8B text MLP has width 3,584 across 24 layers. The 4B MLP has width 9,728 across 36 layers. Verify these values against the pinned source revision when freezing the run. [Qwen3.5 config](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json) · [Qwen3 config](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/main/config.json)

Gate the model-quality sweep on the intact 4B parent meeting Study 001's proposed 16/20 guided-inline development-pair threshold and the harness passing its tool loop on development data. Diagnose minimal-arm failures separately. If the parent fails the gate, stop before collecting pruning comparisons or opening sealed data. The 0.8B smoke test is an instrumentation check. Treat a model as eligible for a reasoning-retention claim only after it independently meets the same intact-parent gate.

## Calibration and controls

For each layer and original intermediate index i, let aᵢ(x) = SiLU(W_gate[i, :] x) × (W_up[i, :] x) and y(x) = W_down a(x). One scalar gate mᵢ multiplies aᵢ at every position in one example. Setting mᵢ to zero is a masked intervention. The same retained indices slice rows of W_gate and W_up and columns of W_down for physical compaction. Keep residual width, attention state, and any down-projection bias fixed.

Generate aggregates on the intact model with all gates set to one. Use the same rendered prompts, calibration mixture and checkpoint across methods within a model. Fix aggregation order and record the collector and its numerical precision. Measure and preserve these controls:

| Arm | Remove first within each layer |
| --- | --- |
| Random | Uniform permutation of channel indices without replacement. Report seeds 17, 29, 47, 71 and 101 separately and their aggregate. |
| Magnitude | Lowest squared L2 norm of the concatenated gate row, up row and down column. |
| Activation | Lowest mean absolute post-SwiGLU activation over non-padding prompt positions, averaged per prompt and then within family. Combine factual and reasoning families with equal group weight. |
| Differential | Highest Fᵢ − Rᵢ. Fᵢ is the family-weighted mean of the positive part of ∂s/∂mᵢ on factual prompts. Rᵢ is the family-weighted mean of the absolute value of the same derivative on reasoning prompts. |

Here s is mean teacher-forced log probability per canonical answer token. Compute the derivative for each example with respect to its one shared channel gate and then apply the positive part or absolute value before aggregation. Keep the factual and reasoning answer format and length distributions comparable. This first-order proxy measures a local sensitivity. Verify the sign and scale on development examples by comparing a small scored gate change with an observed change in s before using it to rank channels.

Use disjoint calibration families for closed-book facts and inline reasoning, with documented parent screening for calibrated facts. Screen held-out facts using the intact parent's independently predeclared paraphrases before evaluating candidates. Separate the screening rubric from candidate scoring and report coverage. Keep development and sealed evaluation families disjoint from calibration and from each other. Tools and sealed examples do not enter scoring or quantizer calibration. Any choices made using development outcomes must be frozen before the sealed evaluation. Include the intact parent and a smaller native model as external controls. Keep checkpoint, template, prompt budget, context, quantizer and sampler fixed for eligible same-parent comparisons.

## Sweep and materialization

Sweep 5%, 10%, 20%, 25% and 40% of MLP channels per layer. The 0% identity mask is a plumbing check. Use alignment 1 for masked evaluations. For width W and integer percent p, remove floor(Wp/100) before alignment. Round retained width up to the next multiple of the chosen alignment, which must divide W. This may yield an identity plan or duplicate widths when alignment is coarse. Report achieved channel fractions and identify duplicate widths. For deterministic methods, break score ties by removing lower original indices first. Reuse the same ordering across cuts within a method and seed, so masks are nested. The retained indices preserve original order.

| Requested cut | Qwen3.5-0.8B channels removed per layer | Qwen3-4B channels removed per layer |
| ---: | ---: | ---: |
| 5% | 179 | 486 |
| 10% | 358 | 972 |
| 20% | 716 | 1,945 |
| 25% | 896 | 2,432 |
| 40% | 1,433 | 3,891 |

Before candidate export, choose the alignment required by the pinned runtime and quantization types. If alignment changes the plan, repeat the development comparison at the achieved widths for each arm and freeze the resulting masks before evaluation. Check all slice axes, zero-cut logits, masked versus compacted logits on short text and history prompts, tokenizer and cache behavior, actual tensor types and loadability. Predeclare numerical tolerances and record the independent reference and precision. Do not compare a runtime-masked checkpoint as a size or latency improvement. Measure serialized weights and total artifact bytes for the compacted candidate, then measure runtime only after equivalence, manifest verification and loader checks. Use the same conversion and quantization pipeline for the intact and compacted artifacts.

## Measures and stop condition

On development data, record exact Study 001 pair accuracy by evidence and harness condition, including schema failures and timeouts. On sealed data, use both the Study 001 and held-out domain cases. Report parent-known factual recall across paraphrases, recovery when the decisive evidence is supplied, and paired reasoning accuracy with family-clustered 95% bootstrap intervals. Compare differential to each same-width control directly, including variability over random seeds. Report matched effects when factual decline is comparable and precision supports the comparison.

Complete the predetermined development grid once after the entry gate. A differential mask qualifies to advance if it loses at most one guided-inline development pair relative to the parent and drops recall on at least one parent-known development fact family. Report a development feasibility failure and stop before sealed evaluation if no mask qualifies. If a mask qualifies, freeze the candidate and matched controls before sealed use. Stop if the comparison cannot distinguish reasoning damage from harness failure. Stop a compaction branch when reference equivalence or model verification fails. Use Study 001's provisional target at 25% fewer weight bytes for the later physical-compaction claim. Report a negative or inconclusive outcome when the target, superiority controls or uncertainty bounds fail. Channel cut and serialized weight reduction are different quantities.

Keep aggregate scores, the mask and command, achieved counts, model and runtime revisions, build flags, seeds, raw aggregate metrics and plot source together. Keep weights, sample-level traces and diagnostics local. For a later hardware run, verify model downloads against the manifest, record system swap-out deltas for each inference run, and flag every increase even with full offload. Record physical hardware, cold and warm latency, storage reads, peak footprint, prefill, decode and cost per correct pair under the same tool budget.

## Mask planner interface

The standalone Rust planner operates on per-neuron aggregate scores. It has no model loader or attribution collector. Run this synthetic example from the repository root:

```sh
(
    set -eu
    mask_build=$(mktemp -d)
    trap 'rm -rf "$mask_build"' EXIT
    rustc --edition 2024 -D warnings experiments/phase2b/mask_plan.rs -o "$mask_build/mask-plan"
    "$mask_build/mask-plan" random 1 4 25 1 17
    printf '0\t0\t4\t0\n0\t1\t8\t8\n0\t2\t5\t8\n0\t3\t5\t1\n' |
        "$mask_build/mask-plan" differential 1 4 50 1
)
```

For a scored model, substitute the model dimensions and the chosen cut and alignment, and redirect standard input from the local TSV file. Keep build output in the private temporary directory.

Arguments in order are method, layer count, original width, requested percent cut, retained-width alignment and a seed for the random arm. Random uses SplitMix64 with Fisher–Yates shuffling and consumes no score input. The three score-based methods require headerless TSV rows in ascending zero-based layer and neuron order, with exactly one row per original channel. Columns are layer, neuron and one finite nonnegative aggregate for magnitude or activation, or layer, neuron, Fᵢ and Rᵢ for differential. Use decimal values at enough precision to round-trip the recorded f64 scores. Output starts with a versioned metadata comment and then has one TSV row per layer with its original index followed by the retained indices. Run `scripts/check` for the synthetic checks, including matching gate/up/down slices and verifying a fixed-seed mask.
