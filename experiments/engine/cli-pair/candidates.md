# Native session kernel selection

Use the [projection setup](projection.md), M2, same RNG and five shuffled
rounds after one excluded warmup. Generate the isolated diagnostic with
`python3 experiments/engine/cli-pair/candidates.py > runs/candidates.mm`.
Compile with the projection flags from the repository root. The previous
harness uses the original one-SIMD prompt dispatch. For the current shader
bind 16 bytes of threadgroup memory at index zero for that path.

Hypothesis: sharing activations, scaling grouped partials and pairing
vocabulary rows reduce median GPU time. Require finite output, identical
bits on prompt and head, and absolute difference at most 0.0002 times
(1 + absolute first value) for grouped arithmetic on the last output
of each synthetic batch. Stop on failure, v2 correctness monitor or timeout.
Select faster variants by shape family. Retain the reference for regressions.
These checks are developmental and do not establish model-wide tolerances.

On the selected build run both independent prompt controls, the grouped
fixture and the conversation/reset and forced replay smoke before the
unchanged [12-pair battery comparison](../cli-pair.md). Require normal
pressure at launch. The 1 GiB cumulative limit, warning/critical stops,
forced IDs, two-sided sign test and median ratio interval remain unchanged.
Include every measured pair. Do not attribute the integrated change to
any one kernel. If memory pressure interrupts, preserve partial results.

The first [staging screen](staging.csv) stopped before the single-token
down projection emitted a pair. Exit by assertion does not identify the
offending element. Reject grouped Q6_K and retain ordered Q6_K. Zero
additional swap-outs. Shared-memory staging regressed on both shapes.
For the second screen use two output rows in registers per SIMD group,
avoiding barriers. Test only both prompt shapes and the previously
unreached vocabulary head under the same exact checks and selection rule.

## Physical Apple M2 results, 1 January 2027

Both screens ran on battery on the 8 GB Mac using Metal 2.4 with fast math
disabled. The [second screen](grouped.csv) had no additional system swap-outs.
Median GPU ms per dispatch from five rounds follow. These are synthetic
selection results. They cannot establish end-to-end speed or general parity.

| Shape | Original | Candidate | Decision |
| --- | ---: | ---: | --- |
| 16-token gate Q4_K, shared memory | 1.483 | 5.564 | Reject |
| 16-token down Q6_K, shared memory | 1.590 | 5.385 | Reject |
| Single-token gate Q4_K, grouped scales | 0.221 | 0.187 | Use for native decode |
| 16-token gate Q4_K, paired rows | 1.521 | 1.255 | Use |
| 16-token down Q6_K, paired rows | 1.571 | 1.070 | Use |
| 151,936-row output Q6_K | 5.299 | 3.842 | Use |

To reproduce the first screen apply staging.patch to the shader tree at
3c4a57f, copy head.metal from the new tree and invoke candidates.py with
--staging. The second screen uses the new tree directly. The native session
retains the original prompt path when rows are odd or tokens are not a
multiple of four. Grouped Q4_K changes rounding and may overflow unscaled
partials for extreme inputs. Keep the original ordered arithmetic in the
reference path. Do not infer general numerical equivalence from greedy IDs.
