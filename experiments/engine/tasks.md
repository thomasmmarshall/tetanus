# Engine experiment register

**All tasks proposed and unassigned.** This is a scheduling guide for future agents. Start from the [architecture](../../docs/engine.md) and apply the [shared protocol](protocol.md) to every card. IDs are stable. Dependencies mean accepted evidence or a versioned fixture, never a guess about another agent's working tree.

## Parallel dispatch

| Agent lane | First independent assignment | Next assignments as inputs arrive | Owns |
|---|---|---|---|
| Benchmark | E01 | E03, E14 | Replay inputs, paired reports and promotion evidence |
| Model | E02 | E06, E15 | Tensor inventory, GGUF bindings and lossless layouts |
| Numerical reference | E04 | E10 validation | Independent fixtures, tolerance decisions and mismatch reports |
| Metal decode | E05 | E11, E12 | Matrix-vector kernels, reductions and fused candidates |
| Metal prefill | E07 | E13 | Tiled prompt kernels and attention |
| Runtime | E08 | E09, E10 integration | Buffer lifetimes, command submission and session API |
| Core liaison | E16 | E17 | Candidate descriptions, masked controls and compact shapes |
| Measurement | E00 | E18 | Measurement calendar, power boundary and task accounting |

With four agents, start E01, E02, E04 and E08. Queue E00 before any new hardware timing. E05 and E07 can design synthetic fixtures immediately. Use extra slots for E16 and model-specific investigations as dependencies clear. **Only one agent collects physical measurements at a time.** Other worktrees can prepare protocols or inspect existing evidence without competing for the measurement host.

Each owner uses an isolated topic branch and worktree. Claim one ID and publish its input and output contract before parallel changes depend on it. Keep implementations and results under the owner's scope. The runtime owner integrates shared interfaces and CLI wiring. Coordinate workspace manifests and lockfile changes. Rebase index and prior-art additions before opening each PR. Split larger cards into protocol, correctness and performance PRs as needed. Follow AGENTS.md for checks, review and merge.

### Existing work to consume

Four adjacent efforts provide inputs. Check their actual merge status and accepted scope first.

| Effort | Reuse | Boundary |
|---|---|---|
| [Study 001 pilot, #9](https://github.com/thomasmmarshall/tetanus/pull/9) | Task cases, tool framing and scoring | E18 owns engine comparisons. Never change the study gate to fit engine results. |
| [Phase 2B, #10](https://github.com/thomasmmarshall/tetanus/pull/10) | Retained SwiGLU coordinates and controls | E16 tests execution semantics. Leave ranking to extraction research. |
| [Qwen3 reference, #11](https://github.com/thomasmmarshall/tetanus/pull/11) | Tiny dense full and incremental oracle | E04 extends coverage across precision and shapes. Tiny tied embeddings alone do not validate a real GGUF. |
| [GGUF inspection, #12](https://github.com/thomasmmarshall/tetanus/pull/12) | Tensor directory, types and payload accounting | E02 derives an execution inventory. Stored bytes alone cannot establish active reads. |

If an upstream change is pending, use small invented shapes and explicit expected values. Hold real-model acceptance until the dependency is verified. Never copy an unreviewed implementation into a competing branch.

## Foundation experiments

### E00 · Can we resolve a useful performance difference?

**Needs** physical Mac. Schedule independently. **Output** measurement checklist and noise floor.

- [ ] Compare repeated identical baseline runs labelled A and B. Record thermals, swap, clock alignment and meter sampling resolution. Test idle and known-duration workload windows.
- [ ] Estimate run-to-run spread, false apparent improvement and energy uncertainty. Freeze a measurement window long enough to cover multiple meter samples.
- [ ] Stop after the planned control series. If an apparent 10% gain cannot be distinguished from noise, revise the design before comparisons. Block only energy claims if energy is unreliable.

### E01 · Can we replay the same work?

**Needs** baseline protocol, E00 for timing. **Output** immutable replay manifest for E03, E10 and E14.

- [ ] Pin llama.cpp and effective flags. Capture synthetic token IDs or define an independent deterministic stream shared by both adapters. Keep historical replication separate.
- [ ] Compare two control replays for IDs, positions, number of logits requested, cache depth, termination and layer placement. Include a deliberately mismatched stream.
- [ ] Require exact workload agreement and detection of the negative control. Stop on silent fallback or unknown work. Export workload hashes and counts.

### E02 · Which weights are active?

**Needs** inspector handoff for real models. **Output** per-layer shape table for E03, E05, E06 and E07.

- [ ] Inventory tensor names, dimensions, strides, block sizes, scales, types, aliases and padding. Classify full matrix reads, selected rows, routed blocks and state separately.
- [ ] Reconcile a synthetic tied and untied fixture against hand counts. Reconcile all stored bytes including metadata against verified file sizes.
- [ ] Report logical bytes per step by component with lower and upper bounds for unresolved routing. Stop on unaccounted bytes or unsupported hot tensors. Never infer measured DRAM traffic from file length.

### E03 · Where does llama.cpp spend time?

**Needs** E00, E01, E02. **Output** ranked bottlenecks for E11–E15 and model branches.

- [ ] Profile Qwen3 1.7B prompt and decode separately. Compare traced and untraced controls. Attribute CPU preparation, encoding, waits, GPU operators, state movement and sampling without double-counting overlap.
- [ ] For each candidate, estimate maximum speedup as 1/(1−f) for removable serial fraction f. Check shape-level estimates against observed timings.
- [ ] Pick two interventions with the best plausible request-level payoff. If profiling perturbs timing, use untraced runs for speed claims. Drop hypotheses that cannot reach the chosen gate even under ideal removal.

### E04 · Can the independent oracle catch wrong answers?

**Needs** synthetic reference handoff or fixture specification. **Output** versioned input, intermediate and logit fixtures.

- [ ] Extend the tiny dense cases to unequal heads, Q/K norms, tied and untied outputs, mixed magnitudes, odd widths, chunk boundaries and reset. Compare with a separate tensor calculation.
- [ ] Inject transposed weights, wrong RoPE position and incorrect KV grouping into test inputs. Calibrate absolute and relative bounds separately by precision.
- [ ] Require all planted errors to be detected and clean fixtures to pass frozen bounds. Stop at the first unexplained mismatch. Share values and conventions, never production arithmetic.

## Independent execution components

### E05 · Is packed decode competitive?

**Needs** E02 for real shapes, E04 for validation, E00 for timing. **Output** matrix-vector primitive and shape support table.

- [ ] Start with the dominant verified types. Cover every additional type on the 1.7B path explicitly. Compare register unpacking with a materialised-value control and independent block decoder.
- [ ] Sweep a bounded set of threadgroup sizes on calibration shapes. Check ragged rows, group edges, scales, strides and output reductions on unseen shapes.
- [ ] Report ns/row, logical GB/s, temporary bytes and maximum error per shape. Keep the simplest passing variant within 5% of the fastest. Reject any variant that fails an edge case.

### E06 · Does the model binding preserve the graph?

**Needs** E02, E04. **Output** validated dense Qwen3 descriptor and immutable weight views.

- [ ] Map exact layer order, shapes, orientation, embedding ties, vocabulary projection, rotary parameters and norm scales. Check range arithmetic and lifetime of mapped views.
- [ ] Compare selected decoded blocks and one layer against independent values. Exercise malformed offsets, overlapping ranges, missing tensors and unknown types.
- [ ] Require exact metadata and index agreement, bounded numerical error and early rejection of unsupported inputs. No full-model conversion just to pass the test.

### E07 · Can we process prompts without excessive scratch space?

**Needs** E02, E04 and E00 for measured runs. **Output** prompt multiplication and causal attention baseline.

- [ ] Compare tiled prompt multiplication against repeated scalar rows. Compare bounded attention against explicit causal scores. Test lengths 1, 127, 128, 129 and 512 plus tail chunks.
- [ ] Measure prompt tokens/s, peak scratch, numerical error and time by stage. Verify future tokens cannot affect earlier outputs.
- [ ] Stop on leakage, overflow or drift. Keep the lowest-memory correct path if no throughput gain appears. Preserve an unfused control for E13.

### E08 · Can temporary buffers safely share space?

**Needs** synthetic graph only, E06 for the real plan. **Output** checked allocation map and session budget.

- [ ] Compare dedicated buffers with lifetime-based reuse. Include pending GPU operations, alias alignment, KV growth, conversion copies and cancellation.
- [ ] Poison released ranges in tests. Verify no overlap among live values, no stale session reads and rejection of over-budget requests before allocation.
- [ ] Report predicted and observed high-water marks and planning time. Reject reuse on any corruption. Retain the dedicated path as a diagnostic control.

### E09 · How much submission overhead can we remove?

**Needs** E08 and E00. **Output** validated command schedule for E10.

- [ ] Replay identical dependent work with per-operation waits, grouped commands and a token-level completion boundary. Include an empty control and a realistic chain.
- [ ] Measure encoding, submission, GPU time, host waits, wall time and cancellation latency separately. Validate hazards and outputs under repeated session resets.
- [ ] Stop on races or stale results. Keep the simplest schedule within 5% of the best valid end-to-end time. Do not extrapolate isolated dispatch costs.

## Integration and optimisation

### E10 · Can Qwen3 1.7B complete a session correctly?

**Needs** E01, E04–E09. **Output** first integrated session and discrepancy report.

- [ ] Wire embedding, norms, QKV, rotary positions, grouped attention, KV updates, residuals, SwiGLU and final projection. Start with host greedy selection and fixed IDs.
- [ ] Compare one layer, all layers, chunked prefill, teacher-forced decode and free generation in that order. Compare against E04 and pinned llama.cpp. Check template, tokenizer, EOS, reset and interrupted sessions before interactive use.
- [ ] Stop at first divergent stage. After correctness, measure both baseline workloads. Below 90% route the deficit to E03 and targeted repair. Block architecture expansion until parity gate passes.

### E11 · Does fusion remove a measured bottleneck?

**Needs** E03, E05, correct E10. **Output** one independently switchable fusion per trial.

- [ ] Choose a profiled boundary such as gate/up plus SiLU, rotary plus cache write, or norm plus scaling. Compare identical arithmetic with fusion disabled.
- [ ] Measure dispatches, temporary traffic, GPU time and complete request latency. Check shape tails, precision changes and register pressure where observable.
- [ ] Reject on numerical drift or no repeatable request benefit. Do not combine winners before measuring each separately.

### E12 · Does specialisation repay preparation?

**Needs** E03, E09, correct E10. **Output** shape-selection table and preparation budget.

- [ ] Compare generic versus shape-specialised pipelines with identical packing. Separately test plan reuse versus rebuilding. Change device, model digest, context and kernel version to exercise invalidation.
- [ ] Count compile time, plan bytes, first-token latency, warm throughput and break-even reuse. Include a one-request session.
- [ ] Reject stale hits and variants that fail to amortise within the declared usage distribution. Keep a generic fallback for valid uncalibrated shapes.

### E13 · Which prefill strategy wins on evidence-heavy requests?

**Needs** E03, E07, correct E10. **Output** context-dependent prompt policy.

- [ ] Compare fixed versus calibrated tile and chunk choices at 128, 512 and 2048 tokens. Hold decode constant. Include repeated-row and existing tiled controls.
- [ ] Measure time to first token, peak scratch, prompt throughput and full 512+32 latency. Verify final KV state by continuing decode.
- [ ] Reject configurations that gain prompt throughput at the expense of the declared memory or request-latency gate.

### E14 · Should we use Tetanus for this workload?

**Needs** E03, E10 and selected interventions. **Output** one decision row per model and workload.

- [ ] Replay stock llama.cpp, tuned llama.cpp, basic Tetanus and the winning combination. Remove each optimisation once to expose interactions.
- [ ] Apply paired thresholds and confirmation session. Report model digest, workload, pressure, speed, memory, quality status and uncertainty.
- [ ] Record keep, investigate or park. Keep llama.cpp as default pending E18. Reopen only with new evidence after the two-attempt limit.

### E15 · Does lossless packing pay for itself?

**Needs** E02, E03, E06 and correct E10. **Output** layout decision independent of quantisation.

- [ ] Compare native GGUF blocks with one shape-aligned reorder. Verify exact reconstructed blocks including scales. Account for padding, copies, extra disk and preparation peak.
- [ ] Measure repeated traffic, time and break-even requests against native execution. Compare mapped versus copied access separately.
- [ ] Reject if any value changes, preparation exceeds budget or realistic reuse cannot recover conversion cost. Treat requantisation as a separate quality experiment.

## Core and task evaluation

### E16 · Can compaction preserve a masked computation?

**Needs** synthetic coordinates immediately, then E04 and Phase 2B handoff. **Output** paired masked and compact fixtures.

- [ ] Freeze parent digest, per-layer retained indices and ordering. Select matching gate/up rows and down columns. Compare all-kept, one removed group, ragged, random and reordered cases.
- [ ] Compare masked versus compact outputs in high precision first. Test block-compatible quantised coordinates separately. Account for padding and group scales.
- [ ] Stop on index ambiguity or error beyond frozen bounds. If compaction forces new scales, classify that arm as requantisation and require E18. Never infer a capability result from synthetic equivalence.

### E17 · Do fewer retained channels actually cost less?

**Needs** E16, E05 and E10 for whole requests. **Output** measured width and cost table for extraction researchers.

- [ ] Hold coordinates fixed across dense masking, physical compaction and padded compact layouts. Separately compare neighbouring aligned retained widths with matched ranking controls.
- [ ] Measure payload, active bytes, kernel and request time, footprint and energy. Return per-layer discontinuities to the extraction team.
- [ ] Stop if the candidate cannot preserve E16 semantics. Keep slower smaller shapes in the report. Different widths require separate E18 quality checks.

### E18 · Are we making more correct decisions per joule?

**Needs** E00, E14 and accepted Study 001 harness. Add E17 only for a core comparison. **Output** deployment recommendation.

- [ ] Freeze task families, paired quality margin, sample size, refusal checks, tool budgets and energy boundary. Run development cases before opening sealed evaluation.
- [ ] Compare available parent/core and engine combinations. Report exact correct cases, unsupported guesses, tool failures, retries, output lengths, joules and latency by condition.
- [ ] Apply the shared quality and performance or memory gates. Leave adoption undecided if uncertainty crosses the margin or energy coverage is inadequate. Preserve negative and unsupported comparisons.

## Independent model extensions

Start profiles after E00–E03. Start new integrated paths only after E10 passes. Each row is a separate assignment. Return through E14 and E18 for any proposed default.

| ID | Hypothesis and tasks | Control and metric | Stop or advance |
|---|---|---|---|
| M01 · Qwen3 4B | Bound scratch, then vary KV capacity separately at 512, 2048 and near 4096 total tokens. | Matched llama.cpp and dedicated-buffer Tetanus. Peak footprint, swap, latency. | Stop on pressure cutoff. If baseline pressure does not recur, drop swap attribution. Apply memory gate. |
| M02 · Qwen3.5 0.8B | Isolate recurrent layers and attention. Compare incremental state with fresh replay across chunks, cancellation and reset. Then test grouped submission. | Independent state oracle and llama.cpp. State error, waits, decode latency. | Stop on state drift or if waits cannot explain a worthwhile gain. |
| M03 · Gemma 4 E2B | Trace selected embedding rows and host handoffs. Test bounded staging against existing lookup at identical row IDs. | Matched llama.cpp and unchanged lookup. Prompt p95, transfer bytes, footprint, swap. | Stop on row mismatch or pressure. Advance only if variance reduction survives repeat sessions. |
| M04 · Granite 4.1 3B | Identify dominant shape by time share. Replay it under generic and calibrated kernels. | Same-model control. Logical bytes, ns/row and full request time. | Park if no shape can explain the target improvement. Never use Qwen file size as the control. |
| M05 · Muse Glimmer 30B | Verify actual tensor encodings and routed blocks. Replay synthetic routing with a bounded cache, then synchronous versus coalesced reads with identical routing. | Resident subset and synchronous loader. Useful bytes, hit rate, wasted prefetch, p95 stalls and device reads where observable. | Stop before full inference if the working set or read budget fails. Without counters limit claims to application reads. Keep the CPU capacity probe separate. |

## Ternary core workstream

See the [study design, controls and stop rules](ternary.md). T01 can start alongside E04. T02 can prepare synthetic shapes alongside E05. T03 can plan the training budget in parallel, then wait for measured viability. T04 returns through the normal deployment gates.

| ID | Owner | Inputs | Handoff |
|---|---|---|---|
| T01 | Numerical reference | E04 conventions | Independent signed-code fixtures, group scales and byte ledger |
| T02 | Metal decode | T01, E00, E05, E07, E17 shapes for confirmation | Winning layout and actual cost by compact width, or a stop report |
| T03 | Training | T02 winner, E16 candidate, frozen quality margins | Matched students, sensitivity results and training costs |
| T04 | Benchmark | T03, E10, E14 and E18 procedures | Per-model keep or reject decision with quality, energy and break-even evidence |

## Conditional follow-ups

| ID and dependency | Treatment and control | Evidence and stop rule |
|---|---|---|
| X01 · E18 | Reuse identical token prefixes versus full replay with the same suffix. Include changed policy, position, model, session boundary and eviction cases. | Check fresh logits and isolation first. Stop on stale reuse or leakage. Charge retained state against first-token savings. Review trust boundaries before sharing state. |
| X02 · E15 and E18 | Calibrate optional precision refinements against static low, high and equal-byte mixed precision. Freeze the trigger before evaluation. | Charge scales, extra reads, trigger, recomputation and KV rebuilding. Stop on invalid state reuse or no matched-quality energy win. |
| X03 · M05 and E18 | Compare fixed residency with routing-aware residency under identical memory caps and request order. | Report actual reads where observable, evictions, stalls and task cost. Reject gains explained only by warm caches or altered routing. |
