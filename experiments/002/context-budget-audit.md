# Study 002 context budget audit

Hypothesis. Every registered development cell fits 2,048 context positions when the trace count includes the entire templated prompt and reserves the full generation budget.

Audit only the inventory aggregate from the registered preparation path. Check an inventory total of 324 and exactly 108 entries per arm. Recompute each maximum required count from the maximum full prompt count and the fixed arm reserve. Reserves are 16 for Instruct, 145 for Thinking-128 and 529 for Thinking-512. They include the 16-token final including EOG, the arm's full thought cap and one closure token for Thinking. Since the reserve is constant within an arm, the maximum required count tests every cell in that arm given a complete inventory. A context sized at that maximum fits exactly. Check that the reported counts strictly above 1,024 and 1,536 are consistent with their limits, total and maximum. These counts describe reduced context candidates.

Use invented aggregates to test exact fit, one-token overflow, incomplete coverage, inconsistent maximum and contradictory threshold counts. Stop before evaluating the inventory on any failed synthetic control or missing source provenance. Record each arm's maxima and headroom. A claim that prompts were untruncated requires confirmation that the reviewed inventory counted the complete prepared token tuples with no intermediate trimming. The audit does not rerun tokenization. It does not establish model quality, pressure or hardware performance. No sealed inputs.

The independent input is the per-arm histogram of untruncated prepared prompt lengths. Require each histogram to contain exactly 108 positive-count cells and reject malformed lengths. Verify its producer's SHA-256 of compact, sorted-key JSON without a trailing LF. Recompute maximum full prompt length, maximum required length, and both overflow counts from the histogram and compare them to the inventory summary. Reject duplicate JSON keys at both file boundaries before computing the digest or comparing values. Stop on a digest or value mismatch.

The checked-in preparation path renders the whole user message and generation prefix, including the Thinking opener where applicable. The native tokenizer first determines the needed output capacity, allocates that exact capacity and checks that the second call fills it. Preparation rejects a prompt and reserve that exceed the context. Verify that the inventory source revision uses this path and counts its complete token tuple when attributing the histogram.

Five synthetic controls passed with `python3 -B experiments/002/test_context_budget_audit.py`.

## Inventory cross-check

The [published histogram](prompt-lengths.json) matched the inventory producer's canonical SHA-256 `2181d0a0222c1ed496828cc4e5639020878ca00f21b8bbde8e40aa6d1d117278`. The independent validator compared all 324 histogram counts, per-arm maxima and both overflow counts with the aggregate summary from [the inventory run](inventory.md#2027-01-01-physical-vocabulary-inventory) at `c86e6dbd7edc6de04d027d6699bd2b3fef04d525`. The producer verified that the three arms covered the same 108 cases and counted the entire prepared prompt token tuple, including the Thinking opener. The native tokenizer takes the full rendered prompt and requires the complete token array.

| Arm | Cells | Maximum prompt | Reserve | Maximum required | Headroom at 1,024 | Headroom at 2,048 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Instruct | 108 | 201 | 16 | 217 | 807 | 1,831 |
| Thinking-128 | 108 | 203 | 145 | 348 | 676 | 1,700 |
| Thinking-512 | 108 | 203 | 529 | 732 | 292 | 1,316 |

All 324 cells fit within 1,024 positions without prompt truncation under the registered token reserves. The smallest margin was 292 positions. Both reduced capacities had zero overflow cells. The arithmetic audit used the vocabulary-only inventory. Physical context allocation has its own [memory readiness checks](allocation.md).
