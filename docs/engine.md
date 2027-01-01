# Rust and Metal inference on the 8 GB M2

**Proposed programme · 2027-01-01 · No engine implementation or new measurements.**

Can a shared Rust runtime with a specialised Metal execution plan for each model beat llama.cpp at batch one? Start with Qwen3 1.7B. Keep llama.cpp available for every supported model. Promote a Tetanus path only where the [comparison rules](../experiments/engine/protocol.md) justify it.

[Agent assignments and experiments](../experiments/engine/tasks.md) · [Prior work](prior-art.md#model-specific-metal-inference--2027-01-01) · [System constraints](systems.md)

## Three decisions we need to make

1. **Engine.** On byte-identical weights with matched arithmetic and context, how much time goes to useful GPU work, memory traffic, dispatch and waits? If two targeted improvements fail to produce an end-to-end win, keep llama.cpp for that workload and publish the limit.
2. **Representation.** Can a different lossless packing or physically compact layout reduce reads enough to pay for preparation, additional storage and peak RAM? Report the break-even request count. A new quantisation or changed set of neurons gets its own quality comparison.
3. **Application.** Which combination delivers the most correct reconciliation decisions per joule, including evidence, tools, retries and failures? Preserve the intact parent and run the same core on both engines wherever supported. Mark missing comparisons explicitly.

The first milestone is a numerically correct warm Qwen3 1.7B session at 90% of llama.cpp throughput in **both** prompt processing and decode. This buys a platform for experiments. The separate adoption test asks for a reproducible user benefit.

## Model decisions

Historical means from the [physical M2 runs](../experiments/baseline/results.md) at llama.cpp 7b923e60a. The two speed columns are synthetic tokens/s. Re-establish the controls on the test day. The last column gives a hypothesis to test, with no Tetanus results yet.

| Model | pp512 | tg128 | System swap increase | Decision and first question |
|---|---:|---:|---:|---|
| Qwen3 1.7B | 660.52 | 64.37 | 0 | First implementation. Expect modest headroom. Can we sustain 70.81 t/s or better if the control repeats? |
| Qwen3 4B Instruct 2507 | 262.62 | 29.76 | 694 MiB | Reuse dense kernels. Can we reduce peak footprint and repeat without pressure at comparable latency? |
| Qwen3.5 0.8B | 1401.15 | 99.12 | 0 | Small-model latency candidate. Measure recurrent state and dispatch before committing to a second architecture. |
| Gemma 4 E2B | 934.57 | 40.96 | 127 MiB | Investigate host row lookup and wide prefill variance. Prioritise tail latency and residency. |
| Granite 4.1 3B | 284.40 | 31.53 | 0 | Compare its shape and operation profile with Qwen3. Reuse kernels only where validated. |
| Muse Glimmer 30B | — | 0.0474* | 212 MiB | Separate capacity study. Establish a viable read budget before building an expert loader. |
| Extracted core | — | — | Unknown | Most promising if extraction eliminates physical traffic. Test compact versus masked execution at fixed retained coordinates. |

\* Muse used four CPU-only steps. No Metal speedup can be inferred from that comparison. Swap counters are system-wide. No task quality or energy ranking follows from these runs.

[BaseRT](https://arxiv.org/abs/2607.00501) reports 1.13–1.34× decode throughput relative to llama.cpp on its base M3 comparisons. This supports investigating specialisation. Hardware, formats and comparator revisions differ. Do not use those ratios as M2 forecasts.

## Proposed execution path

| Stage | Rust responsibility | Metal responsibility | Evidence required |
|---|---|---|---|
| Open | Verify manifest and parse bounded GGUF metadata. Resolve aliases, architecture, tensor types and shapes. | None | Reject unsupported layouts before allocating device resources. |
| Prepare | Select graph, packing, pipelines, state capacity, scratch lifetimes and offsets. Account for temporary copies. | Compile selected shape variants and retain pipeline states. | Separate preparation time, first request and warmed requests. |
| Prefill | Chunk input within budget, track absolute positions and causal boundaries. | Tiled matrix multiplication and attention over many tokens. | Validate whole versus chunked prompts, including the last partial tile. |
| Decode | Reuse the plan and session state, submit dependent work with minimal host waits. | Packed matrix-vector reductions, state updates and final logits. | Compare teacher-forced logits, memory traffic estimates and inter-token latency. |
| Respond | Start with deterministic host sampling and matched stop rules. Keep tools and scoring outside kernels. | Consider device sampling only after profiling transfer costs. | Check token IDs, stopping, cancellation and session reset. |

Use the existing Rust Metal bindings and direct Metal Shading Language first. Keep platform-independent model descriptions separate from Apple resources. Keep the scalar reference independent of production unpacking, kernels and scheduling. Give the planner immutable model data, a hardware profile and a request envelope. Give each session exclusive mutable state. Start with one sequence and one in-memory plan. Introduce crate boundaries as interfaces stabilise.

For a persistent plan, key by model digest, layout and kernel versions, engine build, device, OS/compiler, context bucket, batch and precision. Reject stale entries and fall back to planning again. Keep derived weights and traces local. Any new persistent cache or model trust boundary needs a security review and corresponding SECURITY.md update before use.

## Budget before optimising

The [hardware study](../experiments/000/results.md) measured 84.51 GB/s logical GPU throughput for a 256 MiB F32 matrix and 215–287 µs host time for an isolated empty dispatch. Neither measures quantised token traffic or the incremental cost of a dispatch encoded alongside others.

- Estimate streaming time as active logical bytes per step divided by measured throughput for the relevant shape and format. At 84.51 GB/s, streaming 1 GB once would take 11.83 ms. Count selected embedding rows, weight blocks, scales, padding, state reads and writes separately. Keep measured device counters distinct from estimates.
- Estimate peak memory from resident weights, state, overlapping temporary lifetimes, command resources and conversion copies. Compare with observed footprint and available working memory. Reserve headroom for macOS. Never assume all 8 GB are available.
- Estimate request time as prompt tokens divided by prefill rate plus generated tokens divided by decode rate, then measure the real request. At the historical 1.7B rates, 512 input and 32 output tokens give roughly 775 ms plus 497 ms. A 25% faster prefill saves about 155 ms versus 99 ms for the same decode improvement. Real requests include first-token accounting, context growth and tools.
- For a one-time preparation cost C and positive per-request saving S, break-even is ceil(C/S) requests in the same units. Report time and energy independently. If S is zero or negative the preparation never pays back on that metric.

## Coordination with reasoning research

Request an immutable candidate description with parent revision and digest, layer shapes, retained indices and order, attention/KV configuration, precision and group boundaries, routing or activation summaries where applicable, and reference outputs on synthetic inputs. Record which split informed selection. Never fit widths to sealed outcomes.

Return actual packed bytes, padding, state size, measured latency and energy by layer shape. First compare equal coordinates. Then let extraction researchers evaluate neighbouring aligned widths as **different models**, with the same quality controls. A zero mask can leave all memory reads intact. A smaller irregular tensor can lose to a wider aligned one. Both are useful negative results.

The [task register](../experiments/engine/tasks.md) separates this interface from extraction itself. The dense engine can proceed without waiting for a successful core.

## Train for ternary execution

The [ternary core study](../experiments/engine/ternary.md) connects physical compaction to training. Start with compact gate, up and down projections. Use groups of signed ternary codes and a scale per group. Keep attention, embeddings, norms and output at control precision. Feed measured group sizes and fast widths back to training before committing to a student. A trained student is a separate model from a frozen extraction.

At two bits per code, even perfect packing only halves the code bytes of an ideal four-bit matrix. If that matrix accounts for 60% of step bytes, the ideal saving is 30% overall before scales, alignment, activation traffic and unpacking. Measure against actual GGUF blocks. The first question is whether a complete layer gets cheaper on this M2.
