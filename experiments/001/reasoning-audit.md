# Study 001 · Retrospective audit

This is post hoc. The published aggregate outcomes were already known. Before opening individual retained outcomes for this audit, the questions were whether one record role dominates omissions and whether correct decisions on genuine policy flips coexist with failures on unchanged controls. Compare receipt-present and absent pairs separately within each arm. Count decision-correct worlds, both-correct families, and omitted roles. Compare constant, policy-only and receipt-aware lexical rules on the same answer keys. Stop on incomplete or inconsistent records. No new inference, threshold changes or sealed data.

## Decisions separately from invoice scoring

Both policies require the same missing-receipt action. Otherwise every receipt confirms fewer units than ordered, so the full-hold and partial-payment clauses require opposite actions. A pair passes here only when both decisions match their keys. The [original strict gate](diagnostics-results.md) still requires all fields and remains at 0/20 against 16 required.

| Development arm | Flip worlds | Flip pairs | Unchanged worlds | Unchanged pairs |
|---|---:|---:|---:|---:|
| Earlier grammar probe | 11/12 | 5/6 | 0/4 | 0/2 |
| Earlier worksheet probe | 8/12 | 2/6 | 0/4 | 0/2 |
| Earlier gate | 31/36 | 13/18 | 0/4 | 0/2 |
| Citation baseline | 11/12 | 5/6 | 0/4 | 0/2 |
| Guidance | 11/12 | 5/6 | 0/4 | 0/2 |
| Worksheet | 9/12 | 3/6 | 0/4 | 0/2 |
| Both | 10/12 | 4/6 | 0/4 | 0/2 |

The absent cells reuse two families per set. Across repeated citation arms every hold decision passed (24/24). Partial payment passed 17/24 and the seven errors were holds. With no receipt, the model chose six holds and two partial payments. It never requested the record. Earlier diagnostics retained field failure flags only, so wrong classes and omitted IDs there cannot be recovered.

## Which citation failed

The [citation run](citation-results.md) omitted the invoice 7, 6, 8 and 8 times in baseline, guidance, worksheet and both respectively. Baseline also omitted one goods receipt. No order or policy was omitted. No extra records appeared. All missing-receipt evidence sets passed.

The [generator and scorer](../../crates/tetanus-cli/src/evaluation.rs) require the invoice, order, policy and available receipt. The original prompt asks for records used and its checklist names order, receipt and policy. A reader could treat the target invoice as implicit. The invoice repeats order quantities and prices, so evidential necessity and exact membership can also diverge. Explicit guidance names all roles yet 14 of 24 guided present responses still omit the invoice. Wording alone cannot establish why. Keep the strict key fixed and report membership separately from decisions.

## Shortcut bounds

These are analytical decision baselines on one eight-family citation set. A constant hold gets 6/16 worlds and 0/8 pairs. Always requesting gets 4/16 and 2/8. Following only the first policy verb (Withhold or Authorize means hold, Pay or Release means partial) gets 12/16 and 6/8. Checking first for a visible goods receipt record and requesting if absent raises this to 16/16 and 8/8 by construction. No multiplication or reference binding is required. This shows what the fixtures permit, without attributing a strategy to the model.

For isolation, vary which referenced receipt exists while holding visible record count constant. Include irrelevant receipts, matched paraphrases that preserve the decision, and quantities on both sides of a threshold under the same wording. Balance labels within each surface cue. Reject a suite where a predeclared cue rule can solve the contrast families. Preserve this invoice task as a downstream check.

## Model options

1. First compare [4B Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) with [4B Thinking-2507](https://huggingface.co/Qwen/Qwen3-4B-Thinking-2507) as deployed systems. Post-training and templates differ. The latter supplies an opening thought marker in its template. Verify rendered tokens and the transition to constrained final output on each pinned backend. A five-line grammar applied at the first thought token would change the task.
2. For capacity, cross original hybrid [1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) and [8B](https://huggingface.co/Qwen/Qwen3-8B) with native thinking on and off, subject to fit. Original hybrid [4B](https://huggingface.co/Qwen/Qwen3-4B) can provide a midpoint. Estimate within-checkpoint mode differences separately from within-mode size differences. Neither 2507 model substitutes for a hybrid midpoint. Architecture and training still vary.
3. Hold tasks, public label grammar, scorer, seed schedule, quantization recipe and context constant. Compare equal total output ceilings separately from explicit reasoning allowances plus a protected common final budget. Equal token caps do not equalize compute. Track actual input, reasoning, final tokens, runtime, swap, missing finals and truncation. Keep every scheduled case in the denominator. Use one matched sampler for the controlled contrast and label any publisher-specific sampler comparison separately. Do not generalize the earlier 256-token greedy result to long thinking.

These are design options only. No downloads, generation, training or gate change. [Search record](../../docs/prior-art.md#retrospective-policy-and-citation-audit--2027-01-01).

## Reproduction

Use the [earlier run record](diagnostics-results.md) and [citation run record](citation-results.md) for hardware, revisions, flags, seeds and swap evidence. After a locked debug build, run `python3 -B experiments/001/reasoning_audit.py "$DIAGNOSTICS_JSONL" "$CITATION_ROWS_JSONL"` with the two retained local files. The [audit](reasoning_audit.py) checks the published aggregates before summarizing. Only aggregate counts belong in Git.
