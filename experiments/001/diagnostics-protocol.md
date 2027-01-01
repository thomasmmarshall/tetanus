# Phase 2A · Isolating format, arithmetic and retrieval

Frozen 2027-01-01 before inference. The [original pilot](results.md) remains the baseline. Its Qwen3 4B guided inline score was 0/20. This experiment uses only new synthetic development data. It does not open any calibration or sealed evaluation set.

## Comparisons

Generate eight purchase families with seed `0xd2a694c7fa30b185`. In each family the two worlds differ only in policy wording. Six pairs have a receipt and two pairs lack one. Run all 16 worlds in each of these guided inline arms:

| Arm | Decoder | Arithmetic |
| --- | --- | --- |
| `format-free` | Free generation | Compute from the records |
| `format-grammar` | Static answer grammar | Compute from the records |
| `arithmetic-supplied` | Same grammar | Include the confirmed subtotal and the billed amount minus that subtotal, when the receipt is present |

Hypotheses: the grammar increases strict schema validity, and supplied arithmetic increases complete-pair correctness under the same grammar when the receipt is present. A grammar can change the generated content as well as its syntax. The arithmetic aid gives the calculations `received × unit_pence` and `billed − received × unit_pence` in both worlds, before rule application. It gives no selected outcome or citations. The no-receipt prompts are identical to their format-grammar controls.

The static grammar uses the schema's labels, decision vocabulary, structural consistency rules, arbitrary decimal strings and arbitrary alphanumeric record IDs. It does not receive expected amounts, record IDs, allowed citations, receipt availability or the policy class. It still allows a text CALL request. Keep the prompt, virtual tools and strict Rust scorer identical between the two format arms.

Run one separate retrieve-and-copy episode per family in world A with and without a worked example. The prompt supplies the invoice ID and asks for its billed total in pence. The example uses an unrelated fictional ID and amount. Both arms must actually dispatch a successful `cat` of the named invoice through the virtual tool and return the exact value. Count target reads and exact copies separately as well as their intersection. The hypothesis is that a worked exchange increases that intersection.

## Decision rule

After the diagnostics, run the original guided inline prompt under the format grammar alone on a disjoint set of 20 development pairs with seed `0x86da15a0be74c923`. The frozen intervention is independent of the diagnostic outcomes. No arithmetic assistance. Both raw replies must pass the unchanged strict Rust scorer. Report the feasibility threshold of 16/20 complete pairs, including a separate count for rule-changing pairs and missing-receipt worlds. If fewer than 16 pairs pass, stop before pruning. A pass only establishes development feasibility under this intervention.

Use Qwen3-4B-Instruct-2507 on the physical Apple M2, verify its manifest entry before timing, and keep the original server and generation controls. Use 4096 context, one server slot, greedy seed 42, 256 generated tokens, 24 tool calls and a 60-second deadline per episode. Use separate fresh histories in every world and arm. Shuffle the diagnostic episodes with job seed 42 and the gate with job seed 43. Run each episode once. Count schema, decision, amount, evidence, missing-field and budget failures. Measure wall time, generated tokens and system swap-out page deltas per episode and for the whole server run. Finish the fixed 104 episodes regardless of interim scores. Stop and preserve local logs on infrastructure failure. Use aggregate counts for development diagnosis and draw no sealed, energy or throughput conclusions.
