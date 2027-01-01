# Phase 2A · Can the intact parent pass the purchase task?

**Stop before pruning.** Qwen3-4B-Instruct-2507 solved **0 of 20** guided inline pairs against the prespecified development threshold of 16. It also solved no minimal inline pairs. With the parent already at the floor this score cannot measure a further decline after masking. These results concern this response format and harness. They do not identify an isolated reasoning deficit.

[Protocol and diagnostic amendment](pilot.md) · [Aggregate CSV](profiles.csv) · [Report source](report.py) · [Model revisions and SHA-256](../baseline-models.lock)

## Development profiles

Every model scored **0/20 pairs in each of the four arms**. Gemma solved the same single world in both inline arms. No model correctly completed a missing-receipt world. The only forced stop was Qwen3 1.7B reaching 256 tokens once in guided inline. No case timed out.

| Model in run order | Strict worlds /160 | Recall /8 | Schema failures /160 | Generated tokens | Elapsed s | System swap-out pages added |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 4B | 0 | 8 | 159 | 6,497 | 719.748 | **+267,648** |
| Qwen3.5 0.8B | 0 | 7 | 85 | 6,597 | 160.440 | 0 |
| Qwen3 1.7B | 0 | 7 | 159 | 9,042 | 382.439 | 0 |
| Granite 4.1 3B | 0 | 8 | 42 | 4,406 | 574.972 | **+36,064** |
| Gemma 4 E2B | 2 | 8 | 40 | 6,141 | 409.790 | 0 |

Time and tokens include recall. **Swap increased** during 35 Qwen3 4B and eight Granite episodes. The two affected runs should not be used to rank isolated inference speed.

## What failed

* **Format.** In the guided inline arm, 39 of 40 Qwen3 4B answers failed schema validation. Removing trailing spaces and tabs from each line made 14 of those parseable and none correct. In the minimal inline arm, the same diagnostic rescued three individual answers. The primary score always uses the original reply.
* **Retrieval.** Qwen3 1.7B issued 70 commands in minimal tools and none in guided tools. All 80 tool answers failed schema validation. The pilot recorded whether a tool reply began with the invoice prefix. Scratch can echo that prefix, so treat the CSV invoice count only as an upper bound on episodes with successful invoice reads. The corrected runner also requires a successful record command.
* **Substance.** Granite returned parseable responses in all 80 tool worlds without a single tool call or correct outcome. Valid formatting alone would not solve the task. The eight short recall questions are a sanity check. They cannot establish the knowledge available for selective removal.

First separate the ability to follow the interface from the ability to apply a policy. On fresh development cases, compare the strict interface with constrained output and test a simple retrieve-and-copy task with an explicit example. Keep the existing strict results as the baseline. Require a usable intact-model score before attempting attribution. Calibration, sealed evaluation and physical compaction remain untouched. See the [follow-up development diagnostics](diagnostics-results.md).

## Reproduction and limits

Physical Apple M2 with eight GPU cores, 8 GB unified memory, macOS 27.3.1, Rust 1.101.0 (locked debug build), Python 3.9.6, Homebrew llama.cpp 1.2.0 build 13368 at 7b923e60a. Collected 2027-01-01 at `eec241b`, using the Rust evaluator from `99dc3b3`. Concurrent check builds did not change the evaluator. No LLAMA_* overrides were present. The server selected its default hardware settings. No per-layer offload claim. See the [runner at collection](https://github.com/thomasmmarshall/tetanus/blob/eec241b/experiments/001/pilot.py) for flags and exact prompts. The subsequent guard changes cover interrupted token usage, environment, tool dispatch and diagnostics. The score and prompt rules are unchanged.

Fixture seed `0x6823919946ef2e17`, shuffled job order and generation seed 42. The same 20 families cross four arms with two independent histories per family, plus eight recall prompts per model. All five files passed size and digest checks immediately before loading. Elapsed times start after preparing each prompt and virtual session and include generation, tool exchanges and scoring. They exclude server startup. Prefix caching, background builds and system pressure are uncontrolled. Swap figures are system-wide page deltas from before verification through server exit. The CSV counts only within-episode deltas. Neither is process attribution. No power measurement or sealed result.

To repeat with current guards, run from the repository root on a physical Mac with the locked models and a trusted llama-server on PATH.

```sh
mkdir -p runs
cargo build --locked
python3 -B experiments/001/pilot.py qwen3-4b qwen3.5-0.8b qwen3-1.7b granite-4.1-3b gemma-4-e2b > runs/profiles.jsonl 2> runs/profiles.log
python3 -B experiments/001/report.py < runs/profiles.jsonl > runs/profiles.csv
```

The CSV reports one row per model and arm. Each purchase arm has 40 individual worlds, 20 pairs, 18 policy-changing pairs and four worlds with a missing receipt. A correct pair requires both strict outcomes. Schema errors preclude field scoring. For parseable answers the field error counts can overlap. The calls failure column counts exhausted budgets, while calls_total counts commands. The invoice_total column counts episodes with a matching reply prefix in this collection. Trim counts are additional recoveries among strict schema errors. Durations are milliseconds. Recall has no paired outcomes.
