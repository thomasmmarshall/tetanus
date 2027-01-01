# Study 001 · Citation and arithmetic results

The [registered comparison](citation.md) finished once on 1 January 2027. Adding citation guidance and a worksheet raised strict success from 0/6 to 1/6 receipt-present pairs. One family improved, none regressed, none passed both arms and five passed neither. **The worksheet alone passed the same pair.** Citation guidance produced no strict wins or losses at either worksheet level.

## Paired outcomes

Each cell counts families passing both policy worlds. E adds evidence and missing-field instructions. A supplies the arithmetic worksheet. The last column requires decision, amounts and missing field to pass together.

| Receipt | Arm | Pairs | Strict | Exact evidence | Exact amounts | All except evidence |
|---|---|---:|---:|---:|---:|---:|
| Present | Baseline | 6 | 0 | 1 | 2 | 2 |
| Present | E | 6 | 0 | 2 | 2 | 2 |
| Present | A | 6 | 1 | 2 | 3 | 3 |
| Present | E+A | 6 | 1 | 2 | 4 | 4 |
| Absent | Baseline | 2 | 0 | 2 | 0 | 0 |
| Absent | E | 2 | 0 | 2 | 0 | 0 |

For exact evidence, adding E yielded one win and no losses without A, then no changes with A. For exact amounts, adding A yielded two wins and one loss without E, then two wins and no losses with E. The strict interaction in pair counts was (1 − 1) − (0 − 0) = 0. The secondary combined comparison used E alone for absent receipts and moved from 0/8 to 1/8, with one win and seven passing neither arm.

## World failures

All 56 responses parsed. No episode hit a budget or protocol stop. Among 12 receipt-present worlds per arm, evidence failed in 8 baseline, 6 E, 8 A and 8 E+A responses. Each missed one record. None added an extra record. Across the eight absent-receipt responses, evidence always passed while decision, amounts and missing field always failed. The [aggregate JSON](citation-results.json) preserves joint pass masks by policy, failure counts, paired contrasts and cost totals. Masks list passing fields. Counts across fields can overlap.

The primary net gain of one permits discussion of a separately registered replication only. Six families cannot establish a transfer effect or isolate prompt length. The [earlier gate](diagnostics-results.md) remains 0/20 against 16 required. Pruning stays blocked.

## Execution record

- Physical Apple M2, 8 GiB, macOS 27.3.1 build 26C91. [Runner](citation_runner.py) at `8ca8e3b4a5c0770726c9cb10c1905fbd867c2668`, `cargo build --locked --bin tetanus`, default flags, rustc 1.101.0, Python 3.9.6, llama-server 1.2.0 build 13368 commit `7b923e60a` with AppleClang 21.0.0.
- [Manifest](../baseline-models.lock) size and SHA-256 verified before server startup for Qwen3-4B-Instruct-2507 Q4_K_M revision `a06e946bb6b655725eafa393f4a9745d460374c9`. Fixture seed `0x43cb6921ea570d8f`, shuffle seed 44, greedy seed 42. Context 4096, one slot, reasoning off, cache RAM zero, 256 generated tokens, 24 calls and 60 seconds per episode.
- 56 physical episodes, 2,363 generated tokens, zero tool calls, 248,051 ms summed episode time. All 56 episode windows and the full process recorded zero additional system swap-out pages (16 KiB per page). No speed claim.
- The [reporter](citation_report.py) regraded the local raw replies using Rust. Recompute from the original checkout with `python3 -B experiments/001/citation_report.py < "$LOCAL_ROWS"` after the locked build, setting LOCAL_ROWS to the retained rows file. Compare parsed JSON with the aggregate. Keep prompts, replies and diagnostic logs local. No reruns or replacements.
