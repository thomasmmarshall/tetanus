# Engine comparisons on the physical M2

**Draft for future experiments.** Read the [design](../../docs/engine.md) and [task register](tasks.md). No runs are authorised or reported by this document. Each experiment owner freezes a short protocol under its own ID before collecting measurements. Record departures from this draft and why.

## Comparison matrix

| Question | Control | Treatment | Hold fixed |
|---|---|---|---|
| Runtime | Pinned llama.cpp Metal | Tetanus Metal | Identical GGUF, IDs, state precision, attention semantics, context and output work |
| Optimisation | Validated Tetanus path | One change enabled | Same inputs, kernels outside the change, precision, model and device |
| Packing | Native GGUF blocks | Reordered equivalent blocks | Decoded values, coordinates and arithmetic |
| Compaction | Masked dense parent | Physically retained coordinates | Same surviving values and order, check intermediate outputs |
| Extraction | Intact parent and matched removal controls | Candidate core | Same task families, evidence, tool budget and scoring |
| Deployment | Best verified incumbent | Proposed configuration | Same requests, service boundary, quality requirement and memory budget |

Run both parent and core on both engines if possible. If a format is unsupported, give the remaining paired contrasts and leave the missing cell blank. Do not credit extraction gains to runtime. Report stock and tuned controls separately with the same calibration budget.

## Freeze before measuring

1. Write the primary endpoint, expected direction, minimum worthwhile effect, exact variants and shapes, numerical tolerances, exclusions and stop rule. For a microbenchmark name the downstream request it is supposed to improve. Commit the protocol and record the tested revision.
2. Use [manifest](../baseline-models.lock) revisions and verify SHA-256 before timing. Record derived model provenance and digests. Verification may warm pages. Label first process launch, fresh session and warm execution separately. Only claim cold storage reads with independent evidence.
3. Use the physical 8 GB, eight-GPU-core M2 on AC with fixed thermal settings. Record OS, device, toolchain, release flags, engine SHAs, llama.cpp build and effective backend options. Run the Metal doctor. Reserve the machine exclusively for measurement, including CPU controls. Keep compilation and other agents' inference off it.
4. Use synthetic calibration inputs to select kernel variants and fit tolerances against an independent oracle. Freeze them before development comparisons. Use disjoint development cases to diagnose regressions. Reserve sealed task families for the final frozen comparison. Record generator, seeds, token stream digest and partition IDs. Never tune on sealed outputs.
5. Start with the [baseline settings](../baseline/protocol.md) including one sequence, four host threads for llama.cpp, batch 2048, microbatch 512, F16 KV where applicable and full eligible offload. Record actual attention mode and cache types. Explicitly disclose any mismatch. Do not silently substitute CPU execution.

## Correctness before speed

- Validate packed values against a separate decoder, including scale extremes, partial tiles, alignment, invalid offsets, overflow and truncated buffers. Require exact indices and lossless repacking round trips. Reject invalid blocks.
- Check each operator against scalar Rust or an independently generated tensor oracle. Require finite values and an elementwise bound of absolute tolerance plus relative tolerance times the absolute reference value. Freeze constants per operator and precision before testing. Include near-zero values and mixed magnitudes.
- Check full versus incremental and chunked evaluation, position boundaries, reset, cancellation and failed requests. Compare intermediate tensors and every teacher-forced logit for short fixtures. Report maximum errors, worst location, top-token agreement and margins. Diagnose near ties separately. Free-running text alone cannot localise divergence.
- For changed precision or extraction, repeat the task evaluation even if logits look close. Preserve Study 001 scoring of decision, amount and evidence and report missing-evidence failures separately. The [development pilot](../001/development.md) can identify failures but cannot establish sealed equivalence.

## Workloads and schedule

| Workload | Procedure | Report |
|---|---|---|
| Historical replication | Reproduce pp512 and tg128 using the existing protocol and its five warm repetitions. | Mean and sample SD, full raw aggregate series, effective offload. |
| Paired engine replay | Feed identical token IDs to both engines for pp512 and 128 serial steps from zero depth. Add 128 steps after 512 and 2048 tokens where supported. | Prompt and decode separately, with starting depth and final state size. |
| Interactive | Replay a fixed 512-token request plus 32 generated steps, then a multi-turn case near the 4096 limit. Include a fresh and a reused session. | First token from request arrival, inter-token gaps, total wall time, cancellation and reset. |
| Task | Same synthetic cases, chat template, stop policy, reasoning mode, evidence and tool budget. Preserve natural completion length. | Correctness by class, total tokens, tool calls, retries, time and energy per complete case. |

For development comparisons use ten paired blocks per workload, five AB and five BA in a seeded shuffle (seed 17). Use fresh processes per arm, one identical untimed warmup then five measured requests per process. Preserve process-level means as the paired units. Report median, empirical p95 with sample count, and per-block ratios oriented so larger favours the treatment. Estimate a 95% interval for the geometric mean ratio by resampling paired blocks 10,000 times with seed 23. Treat small-sample tails as exploratory. Repeat the winning configuration in a separate session with order seed 29. Freeze task sample size and paired quality margin separately before sealed evaluation. Do not repeatedly query the sealed set.

Sample system swap-outs before and after **each** inference run, including warmups. Record pages, page size, peak footprint, memory pressure, thermal state and interruptions. Flag every increase, including fully offloaded cases. Keep pressure-affected observations visible and stratify them. Stop on critical pressure, thermal warning, numerical failure, unintended fallback or incomplete execution. Record the failed arm and reason. No extra samples based on observed speed. Predeclare any rerun as a new series.

## Energy and promotion

Choose and validate an energy source before deployment comparisons. Prefer integrated whole-system input energy over a repeatable block of requests, with stable battery charge and screen settings. Record meter, sample interval, synchronisation, idle control and uncertainty. Label CPU/GPU estimates with their narrower boundary. Include preparation at the declared reuse rate, sampling, local tools, retries and failed work. Report unmeasured external costs separately. With unreliable coverage, report latency and leave energy claims open.

Use total correct cases divided by total joules across the same cases. Count failed work in the denominator. At zero correct cases report zero effectiveness for positive measured energy. Keep per-model results separate.

- **Integration gate.** Pass numerical checks and reach at least 0.90× control throughput for both pp512 and tg128. Diagnose misses before adding more architectures.
- **Performance gate.** Preselect one endpoint. Require at least 1.10× geometric mean improvement in throughput, inverse latency or correct decisions per joule, with the interval above 1.00 in both sessions. Require no more than 5% deterioration in the other declared latency metrics and no repeatable increase in memory pressure.
- **Memory gate.** Alternatively require at least 15% lower peak process footprint or removal of repeatable swap increases in matched sessions, with no new pressure and at most 5% latency regression. Investigate background activity before attributing a swap change.
- **Quality gate.** Before adoption require the frozen paired quality criterion, including missing-evidence cases, and working session semantics. If the test is underpowered or the margin undecided, keep the path experimental. If two profile-guided attempts miss the chosen benefit, park that path pending new evidence.

These are proposed engineering thresholds. A faster isolated kernel never promotes a model on its own.

## Evidence for each ID

Keep protocol, results, equations, aggregate samples, plot source, build details and reproducible synthetic fixtures together under the experiment ID. Include a table of controls, exclusions, negative results, uncertainty, decision and next dependency. Update the research log and prior-art record in the same change. Keep weights, prompts with private data, device traces and raw diagnostic logs local. Follow repository checks, physical Mac requirements and independent review for each head.
