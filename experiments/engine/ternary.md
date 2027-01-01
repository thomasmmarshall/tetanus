# Training a compact reasoning core for ternary execution

**Proposed · No training, kernels or timings yet.** Can a student trained with the exact grouping and precision supported by a fast M2 kernel preserve evidence-based decisions while using fewer joules than a compact Q4 student?

[Agent assignments](tasks.md#ternary-core-workstream) · [Common measurement rules](protocol.md) · [Prior work](../../docs/prior-art.md#ternary-core-on-apple-silicon--2027-01-01)

Start with the Qwen3 1.7B execution path and synthetic compact widths. Move to an accepted extracted candidate only when its retained indices, parent, precision and reference outputs are frozen. A 4B candidate requires its own memory screen. Keep the original, frozen compact and trained checkpoints distinct.

## T01 · Establish the representation

**Hypothesis.** A simple packed representation cuts actual weight bytes on retained shapes without requiring full floating-point expansion.

- [ ] Specify logical rows after compaction. For each row group g, reconstruct weight i as wᵢ = s_g × qᵢ with qᵢ in {−1, 0, +1} and a finite nonnegative FP16 scale. Use FP16 activations and FP32 accumulation for the initial comparison. Fix rounding, clipping and all-zero handling before generating fixtures.
- [ ] Start with 64 and 128 weights per group. Map 00 to zero, 01 to +1 and 10 to −1. Reject 11. Pack four consecutive codes per byte, first code in the low two bits. Pad the last group of each row with zeros. Document scale placement, row stride and alignment.
- [ ] Check an independent scalar decoder against hand-computed rows, all signs, zeros, alternating groups, single nonzero coordinates across boundaries, transposed shapes, truncated input and illegal codes. Compare dot products with a separately expanded reference. Require exact codes and scales and the frozen E04 arithmetic bounds.

For R rows of width K and group width G, payload before alignment is R × ceil(K/G) × (G/4 + 2) bytes. Full groups of 64 cost 2.25 bits per weight and groups of 128 cost 2.125. Count tails, row padding, scales, metadata and any second resident layout in the real ledger. Compare against E02 Q4 payload for the same shape. Stop on a decoding disagreement or if no layout reduces bytes. Zero codes confer no automatic skip benefit.

## T02 · Let the hardware select the training layout

**Hypothesis.** Direct unpacking can beat a tuned Q4 path even after charging scales, reductions, dispatch and state traffic.

- [ ] Freeze an E05 shape matrix with gate, up and down projections, near-aligned widths and real E17 shapes when available. Screen single-token decode and E07 prompt tiles separately. Use identical input activations and dimensions.
- [ ] Compare direct packed Metal, the same ternary values expanded before multiplication and the validated Q4 control. Check each quantised path against its own independent reconstructed values. Q4 and ternary approximate the source differently. Report approximation error separately. Profile CPU lookup only if the measured unpacking cost warrants it, including transfer and synchronisation.
- [ ] Report logical bytes, temporary allocation, GPU and wall time, energy where measurable and complete SwiGLU latency. Confirm each winning shape in a full layer with the unchanged components included. Record prompt regressions. Use the shared paired schedule.

Advance only if a layout improves full-layer decode throughput or inverse energy by at least 1.10× on the predeclared representative mix with the interval above 1.00, prompt latency within 5% and no pressure regression. Name the primary metric before timing. Confirm on retained shapes before training. If packing saves space alone, record a capacity result and park the training run.

## T03 · Does training recover quality?

**Hypothesis.** Quantisation-aware distillation can recover errors from direct ternary conversion at the measured grouping.

- [ ] Freeze the parent teacher, compact topology, retained coordinates, source checkpoint, examples, token budget, optimiser, schedule, seeds and validation rule. Use disjoint training, calibration, development and sealed families. Document available training hardware and estimated memory, time and energy before scheduling. Do not assume training fits the inference Mac.
- [ ] Compare the frozen compact model, direct ternary conversion, matched Q4-aware training and ternary-aware training. Use the same teacher targets, sampling order, update budget and evaluation cases for both trained arms. Keep high-precision master weights for updates. In the ternary forward pass use the T02 grouping, rounded scales and codes. Record the gradient estimator, scale fitting and distillation loss. Verify exported inference values against the training forward pass.
- [ ] Start with gate, up and down weights only. On calibration data, restore one projection family at a time to control precision. Freeze one mixed candidate and charge its extra bytes. Keep attention, embeddings, norms, output and KV precision fixed throughout.

Report exact decisions, amounts, evidence, policy flips, missing-evidence behaviour and errors by seed. Freeze quality margins and a training stop budget before updates. Stop on export mismatch, exhausted budget or a development quality miss. Preserve failed seeds. Do not use sealed results to choose layers.

## T04 · Does it pay back?

**Hypothesis.** The frozen ternary candidate improves correct decisions per joule at matched quality after charging preparation and training.

- [ ] Use E14 and E18 with the paired Q4 student, intact llama.cpp parent and available frozen compact controls. Compare common-format weights on both runtimes when supported. Mark unsupported comparisons. Keep numerical kernel effects separate from changes in model capability.
- [ ] Include actual prompt and decode lengths, tools, failed work, conversion, memory pressure and swap deltas. Report steady-state joules per case and total joules at the declared lifetime request volume N. Add training and preparation joules divided by N to each arm's recurring cost per case. Report incremental break-even only for positive recurring savings and comparable quality.
- [ ] Apply the shared energy, quality and latency gates to the frozen deployment comparison. With incomplete training energy, leave lifetime claims open. Return accepted widths, precision exceptions and measured trade-offs to extraction research even for a negative result.
