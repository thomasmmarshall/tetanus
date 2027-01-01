# Study 001 · Citation requirements and arithmetic

Preregistered 2027-01-01 before inference. [Prior work](../../docs/prior-art.md#citation-requirements-and-arithmetic--2027-01-01) · [Earlier results](diagnostics-results.md). No model job is scheduled. No calibration, sealed data, training or pruning.

## Offline rehearsal

From the repository root run the following commands.

```sh
cargo build --locked --bin tetanus
python3 -B experiments/001/citation.py
python3 -B experiments/001/test_citation.py
```

The [script](citation.py) uses the real Rust generator and scorer with a deliberately scripted reply. When the guide is absent it omits the invoice. When the worksheet is absent it requests the receipt even if present. The tests expect six synthetic wins with receipts and two without, by construction. These counts only check wiring. There is no inference backend or saved model output reader in this rehearsal. The model adapter, budget and trace validation, and full aggregate reporting below require separate review before any run.

## Rationale

In the public Phase 2A gate, the grammar yielded 40/40 valid schemas but 0/20 strict pairs. Perfect evidence alone leaves at most 8 receipt-present pairs with correct amounts plus 2 absent pairs. Perfect repairs elsewhere leave at most 12 evidence-correct worlds or 6 pairs. These are ceilings holding other fields fixed. Four missing-field errors cannot be assigned to particular worlds from the marginals. The prompt asks for records used while the scorer expects the invoice, order, policy and any available receipt. Test whether explicitly stating this contract helps when the arithmetic aid is also available. The worksheet alone previously failed to rescue any pairs.

## Registered comparison

Generate eight fresh synthetic development families with Rust fixture_pairs seed `0x43cb6921ea570d8f`. Before running, reject overlaps with previous development families by comparing sorted non-policy records regardless of policy order. Six receipt-present families each contribute both worlds to all four combinations of E and A. Two receipt-absent families each contribute both worlds to E off and on with A off only. The worksheet is empty when absent. Run 48 + 8 = 56 unique episodes once each.

Use the existing guided inline control and static ANSWER_GRAMMAR from [diagnostics.py](diagnostics.py), unchanged tool dispatcher and strict Rust scorer. Apply E first, then A, by appending to the original guided inline prompt including pilot.FORMAT.

- E off adds nothing. E on appends one newline followed by this exact text.

> Cite the invoice, its purchase order, the applicable policy and the referenced goods receipt if available. Include no other records. If the receipt is unavailable, put its ID only in the missing field.

- A off adds nothing. A on appends the existing Facts.arithmetic_aid() verbatim. Compute subtotal = received × unit_pence and remainder = billed − subtotal using visible records. Both worlds receive identical calculations. Neither suffix specifies a selected decision, actual evidence IDs or which policy applies.

Primary hypothesis is more strict receipt-present pairs with E+A than with baseline. Report wins, losses, both pass and neither pass over six paired families. A strict pair requires both unmodified replies to pass. Secondary hypotheses are higher exact evidence-pair counts with E at each A level and higher exact amount-pair counts with A at each E level. Report net changes and the difference between E effects across A levels on strict pairs. Separately report E effects on the two absent pairs. Treat this as descriptive prompt sensitivity. E bundles role guidance with missing-field instructions and changes length. A also changes length. No isolated reasoning or transfer claim.

Also report the combined prompt versus baseline across all eight pairs, using E alone for absent receipts. Keep this secondary because only six pairs receive both interventions. Tabulate joint field pass masks by arm, receipt availability and policy with separate invalid and forced-stop bins. Report evidence omissions and extras, decision, amounts, missing-field and schema failures, pair-level evidence-only and all-except-evidence correctness, and tool calls. Retain every scheduled world in denominators. Invalid replies and budget failures count as failures for all success metrics. Count physical episodes once for cost.

## Execution conditions and stop

Use manifest-verified Qwen3-4B-Instruct-2507 Q4_K_M revision a06e946bb6b655725eafa393f4a9745d460374c9 on the physical M2 with 8 GB, existing pilot server flags, greedy seed 42, context 4096, one slot, 256 generated tokens, 24 calls and 60 seconds per episode. Start lexicographically by (family index, world, E, A), false before true, then shuffle once with Python random.Random(44).shuffle. Fresh histories throughout. Record exact runner commit, hardware, OS, build flags, backend and Python versions, manifest validation before timing, elapsed time, tokens and system swap-out page deltas per episode and across the full process. Flag every increase. Keep raw traces local. No performance claims.

Before inference test that worlds differ only by policy, E is constant across cases, A matches visible arithmetic in both worlds and is empty on absent receipts, and serialized absent inputs with A toggled are identical at fixed E. Reject duplicate or missing physical rows, wrong arm assignments, changed settings and invalid call counts. Exercise strict failure handling and paired counts with synthetic fixtures including a receipt-present request_info error. Keep reference scoring independent of prompt construction.

Finish exactly 56 episodes regardless of interim outcomes. Abort on infrastructure, integrity or verification failure and retain local logs. No replacement episodes or post hoc tuning. Report negative results. A positive primary net gain warrants discussion of a separately preregistered replication only. At zero or negative gain retire the combination for this protocol. Nothing here passes or changes the existing 16/20 gate.
