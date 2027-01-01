# 001 · The missing receipt

**Draft protocol** · [Development pilot and diagnostics](pilot.md). Freeze model revision, prompts, resource limits and sample size after a development pilot and before opening the test set.

## Worked pair

Order O7 authorises 10 units at £30. Receipt R2 confirms 8. Invoice I4 requests £300 for all 10. No VAT, other receipts or previous payments. The only policy in force is P9.

| P9 rule | Release now | Hold | Evidence |
|---|---:|---:|---|
| Pay for confirmed units up to the order limit | £240 | £60 | O7, R2, I4, P9 |
| Hold the entire invoice until the full order arrives | £0 | £300 | O7, R2, I4, P9 |

The evaluator sees the answer key. The model sees one world per fresh session, without labels or its paired case. Shuffle IDs, clause wording, order and decoy records. Include genuinely missing evidence with an explicit request-for-information outcome.

## Design

Cross two factors for identical cases. Give facts inline or in a read-only case directory. Give a minimal interface or add a fixed checklist. Both harnesses expose the same isolated shell, scratch space and budget meter. Disable network and host access. Keep the answer schema and total wall-clock budget fixed. This adapts Freehand, without claiming a reproduction.

1. Pilot on 20 development pairs with the intact parent. Inspect schema failures, timeouts, retrieval errors and arithmetic separately. Pause pruning if fewer than 16 inline pairs are fully right. Diagnose prompt and task difficulty first.
2. On separate calibration data, identify MLP groups whose ablation harms factual recall while sparing evidence-based answers. Sweep proposed 10%, 25% and 40% reductions. Physically compact promising masks. Record actual bytes, including metadata.
3. Compare against intact parent, multiple random masks with identical per-layer widths, magnitude pruning and a smaller native model. Keep quantisation fixed within the pruning comparison. Test distillation separately.
4. Use independent closed-book factual probes with paraphrases and indirect questions. Repeat with the needed facts supplied. Add a held-out domain such as warranty eligibility with unseen rules. Avoid tuning on either test set.

## Decision rule

Score a pair as 1 only when both decisions, amounts in pence and required evidence sets match. Count invalid replies and timeouts as failures. Report paired candidate-minus-parent differences and 95% bootstrap intervals clustered by independently generated case family. Set sample size using pilot discordance. Avoid selecting a winner on test data.

Provisional target at 25% fewer weight bytes is a lower confidence bound above −5 percentage points on tool-assisted paired accuracy in both domains, together with a measurable decline in closed-book recall and recovery given evidence. Test superiority to random pruning. If intervals are too wide, report an inconclusive result. If every control works equally well, ordinary redundancy is the simpler explanation.

Report total joules per correct pair, median and p95 latency, storage reads, peak footprint, swap, prefill, decode, tool calls and retries. Separate cold and warm runs. Never infer energy from token throughput alone.
