# Phase 2A · intact development profiles

Frozen before timing on 2027-01-01. Hypothesis: Qwen3-4B-Instruct-2507 gets at least 16 of 20 pairs exactly right with inline facts and a checklist. Below that threshold stop before pruning and diagnose schema, arithmetic and evidence errors. Also investigate minimal collapse. No sealed or calibration examples. These development comparisons do not establish transfer.

Run all four [fixture](development.md) conditions on the same 20 pairs per resident manifest model (exclude oversized Muse). Score both worlds independently with Rust and require both correct. Separately count complete pairs among 18 changed rules and four individual missing-receipt outcomes. Track whether a tools case reads the invoice and how often it repeats a command. Include eight fixed one-word closed-book recall probes as a descriptive sanity check only. No prompt tuning, retries or dropping failures. Stop on infrastructure errors. Keep model replies local.

Use one local llama.cpp server at a time, model chat template, thinking off, greedy seed 42, 4096 context, one slot, 60 seconds and 256 generated tokens total per world. Supply no prior world history. Report generated tokens, wall time including tools and scoring, forced stops and system swap-out page increases. Exclude model load from case timing. Background work and prompt caching can affect costs. Do not infer energy or isolated throughput.

### Diagnostic amendment before the complete run

We interrupted the initial 3b916c5 series after 30/30 purchase replies failed schema validation and the first recall control passed. One completed episode saw +13,120 system swap-out pages. A separate replay of the first three cases (zero additional swap-outs) showed Markdown-style trailing spaces in all three, alongside contradictory fields or unsupported values. The original runner retained only the schema category, obscuring the cause. Restart the entire matrix with the same prompts, order, budgets and strict primary metric. Also count previously invalid replies that become parseable or correct after stripping trailing spaces and tabs from each line. Keep the interrupted series and diagnostic replay out of the estimates. These are development data.

The server inherits no LLAMA_* overrides. Only textual CALL requests are accepted. A structured tool response is a protocol failure. An interrupted generation has unknown usage, so suppress the entire arm's token total if any case times out, including when reading earlier data. Percentiles use nearest rank.
