# Phase 2A · Format recovered, paired gate still below threshold

**Stop before pruning.** Qwen3 4B solved **0/20** fresh guided inline pairs under a format-only grammar. All 40 replies passed the strict schema and four worlds passed the full scorer. The development threshold was 16 complete pairs. The [original unrestricted pilot](results.md) also recorded 0/20 on its separate guided inline families.

[Preregistered protocol](diagnostics-protocol.md) · [Aggregate CSV](diagnostics.csv) · [Report source](diagnostics_report.py)

## Controlled comparisons

| Guided inline arm on the same eight pairs | Schema-valid worlds /16 | Strict worlds /16 | Strict pairs /8 | Correct decisions in both worlds /6 receipt-present pairs | Correct amounts in both worlds /6 receipt-present pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Free generation | 0 | 0 | 0 | 0 | 0 |
| Static grammar, computed arithmetic | 16 | 1 | 0 | 5 | 1 |
| Same grammar, supplied arithmetic | 16 | 1 | 0 | 2 | 2 |

The grammar removed the observed schema failures on the matched prompts. As a secondary check, trimming trailing whitespace made seven of the 16 free replies parseable and rescued zero strict outcomes. Under the grammar, supplying arithmetic moved the count of amount-correct pairs from one to two and the count of decision-correct pairs from five to two. Complete-pair correctness stayed at zero. These small development comparisons measure the response to the worksheet prompt as a whole.

| Retrieve and copy a billed total | Verified invoice reads /8 | Exact copies /8 | Both /8 |
| --- | ---: | ---: | ---: |
| Without the worked exchange | 0 | 0 | 0 |
| With the worked exchange | 8 | 8 | 8 |

With the example each episode issued exactly one successful invoice command. Without it, two commands were issued and both returned errors. The exact copy plus successful target read establishes the value of the example for this one-step task. The broader tool-assisted policy task still has no passing development result.

## Fresh 20-pair gate

The grammar-only gate used the original checklist and strict scorer with the fresh records. On the 18 receipt-present pairs, 13 had both decisions correct and eight had both amounts correct. None had both complete answers correct. All four missing-receipt worlds failed.

| Failure among the 40 gate worlds | Worlds |
| --- | ---: |
| Schema | 0 |
| Decision | 9 |
| Amounts | 14 |
| Evidence set | 28 |
| Missing receipt field | 4 |
| Forced stop | 0 |

Evidence selection was the most frequent field failure in this gate. The field counts can overlap. Across all 104 episodes there were no forced stops. The gate remains a development feasibility check and does not establish how a pruned model would behave.

## System swap-outs

System swap-outs rose by **1,386,026 pages** over the whole run, from before manifest verification through server exit. Increases were recorded inside 54 of 104 episodes, summing to 1,277,834 pages. The system page size was 16,384 bytes. These deltas describe the system and include pressure from other processes. The CSV retains per-arm timing and usage for reproduction. This run does not establish isolated latency or throughput.

## Reproduction

Collected on 2027-01-01 from runner and evaluator commit `97fef34` on a physical Apple M2 with eight GPU cores, 8 GB unified memory, and macOS 27.3.1 (26C91). The evaluator used Rust 1.101.0 with the locked debug profile, and the runner used Python 3.9.6. The model was Qwen3-4B-Instruct-2507 Q4_K_M from revision `a06e946bb6b655725eafa393f4a9745d460374c9`. Its 2,497,281,120 bytes and SHA-256 matched the [manifest](../baseline-models.lock) before the server opened the file. Homebrew llama.cpp 1.2.0 build 13368 at `7b923e60a` used its hardware defaults.

The [frozen protocol](diagnostics-protocol.md) records seeds, episode budgets and the arithmetic equations. The [runner](diagnostics.py) and [shared pilot server](pilot.py) record exact prompts, grammar and flags. The [aggregate source](diagnostics_report.py) verifies the complete episode matrix and reports separate counts of failed fields among parseable answers. Field errors can overlap. A complete pair requires both strict outcomes. Paired gains and losses count discordant families or, for retrieval, discordant episodes. The arithmetic comparison uses the six receipt-present families.

Run from the repository root with the verified model in `models/` or set `TETANUS_MODELS_DIR` to its location. Keep episode rows and server logs local.

```sh
mkdir -p runs
cargo build --locked
python3 -B experiments/001/diagnostics.py > runs/phase2a-diagnostics.jsonl 2> runs/phase2a-diagnostics.log
python3 -B experiments/001/diagnostics_report.py < runs/phase2a-diagnostics.jsonl
```
