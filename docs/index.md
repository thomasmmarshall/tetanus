# Tetanus · Research log

[Prior work](prior-art.md) · [Study 001](../experiments/001/protocol.md) · [Engine plan](engine.md) · [Prospective Mac memory policy](../experiments/engine/memory-policy.md) · [Ternary core](../experiments/engine/ternary.md)

## 2027-01-01 · Greedy rollout telemetry

The [rollout receipt control](../experiments/engine/phase-report.md#three-step-rollout-control) separates three greedy steps from the earlier fixed-input schedules. The offline report requires explicit selection of the rollout schema. Receipt shape cannot establish token agreement.

## 2027-01-01 · E10 sequence allocation phases

The [three-position sequence ledger](../experiments/engine/forward/all-layer-sequence-bytes.md) reconciles all four partitions. A two-position prefix snapshot carries 1,584,128 bytes. Explicit live payload peaks at 2,388,446,576 bytes in the partitions that snapshot two positions. Allowing immutable storage to survive through final readback raises the conservative bound to 2,388,783,984 bytes.

The [Metal observer](../crates/tetanus-cli/src/inspect/metal_zero/all_layers.rs) exposes device allocation samples after upload, after each successful command wait before prefix checks, and after local immutable handles drop with the arena still live. The last boundary precedes row copies. A high reading there could reflect retained resources or allocator behavior. These snapshots cannot establish peak usage, residency or the cause of system swap. This change adds observation points only. It leaves the earlier swap failure in force and introduces no pool drain or weight reuse.

The [conditional retention ledger](../experiments/engine/forward/sequence-residency-scenarios.md) adds 1,104,423,184 bytes for each hypothetical earlier schedule whose immutable buffers and arena remain live. It preserves the separate host archive and supervisor boundaries. System swap telemetry cannot establish residency of those bundles.

## 2027-01-01 · E10 independent greedy calibration

The [independent CPU oracle](../experiments/qwen3-reference/greedy-oracle.md#calibration-result--2027-01-01) selected IDs 74592, 25 and 576 from three fresh prefixes beginning at token zero. Offline replay verified the frozen receipt and reconstructed all three draws. All 17 host samples showed normal pressure and unchanged swap counters. Candidate agreement remains untested here.

## 2027-01-01 · E10 host greedy draws

The [Rust selector](../crates/tetanus-engine/src/greedy.rs) matched all 12 synthetic [Study 002 winners](../experiments/002/live/replay.json). For a 151,936-element F32 row, choose the lowest token ID attaining the maximum eligible score. Reasoning excludes 151643 and 151645. An explicit nonempty allowed list replaces those exclusions. Reject malformed IDs and any nonfinite eligible score, including a losing one. The [tests](../crates/tetanus-engine/tests/greedy.rs) cover signed-zero ties, ignored nonfinite exclusions and row widths. No tokenizer, controller, model or timing run.

## 2027-01-01 · Shared host probe

The [synchronous sampler](../experiments/engine/host-probe.md) records raw counters before monitor decisions and captures a final pair after a latched stop. Synthetic checks cover cancellation, stale samples, counter resets and a shared timeout budget. No physical observation.

## 2027-01-01 · Study 002 tied weights

[Native 4B embedding and output storage](../experiments/002/tied-storage.md) records when one packed Q6_K table can serve both roles and separates backing bytes from residency. Offline source audit.

## 2027-01-01 · Study 002 mapped views

[File-backed map accounting](../experiments/002/map-accounting.md) separates logical views, covered file offsets, page-rounded spans and independent copies. The rounded historical totals give a conditional overlap bound and cannot establish residency. Synthetic controls passed.

## 2027-01-01 · E10 all-layer allocation accounting

The [independent range reconciliation](../experiments/engine/forward/all-layer-high-water.md) checks all 28 layers, retained taps and outputs, reusable scratch, and guards. The traced arena reserves 2,963,472 bytes at capacity three even when only one row is active. Charging only the active logits would miss 1,215,488 bytes. The figures describe logical allocations. A source-level adapter check places its logical peak at completed readback, with the temporary guard image released before immutable uploads.

## 2027-01-01 · Activation summary payload

The [synthetic byte ledger](../experiments/engine/forward/activation-bytes.md) counts captures, tile storage, metadata, reduction state and session scratch. At width 257 and seven valid rows, the F64 summary reduces value payload from 7,196 to 2,056 bytes against valid-only capture. At the block-zero width of 6,144 it doubles one-row payload and lowers three-row payload while increasing peak logical tap storage in both cases. No hardware traffic or timing was measured.

## 2027-01-01 · E10 host weight bindings

The [pinned weight adapter](../crates/tetanus-cli/src/inspect/metal_zero/layers.rs) borrows one embedding row, 28 ordered layer groups, final gain and explicit output projection under the [Qwen3 protocol](../experiments/qwen3-reference/protocol.md). Synthetic tests check role order and reject tied output and invalid gains. No inference or transfer measurement.

## 2027-01-01 · E10 first-position Metal adapter

The [host adapter](../crates/tetanus-cli/src/inspect/metal_zero/all_layers.rs) uses one tracked serial encoder and the [three-position layout](../experiments/engine/forward/layer-layout.md) for token zero. A synthetic host fixture checks guard and cache integrity, finite rows and 640,512 copied bytes across three residuals, final normalization and raw logits. No model execution or parity decision.

## 2027-01-01 · Three-position archive comparison

The [offline comparator](../experiments/qwen3-reference/layer-sequence-compare.md) requires four Metal schedules to agree on all captured F32 bits before reporting per-position differences from the independent F64 archive. Synthetic controls only. Parity remains Unchecked.

## 2027-01-01 · E10 three-position Metal adapter

The [all-layer sequence adapter](../experiments/qwen3-reference/all-layer-sequence.md) processes the registered partitions of token IDs `[0,42,42]` in one fresh arena per invocation. It checks cache and retained-prefix integrity before returning three token-major rows for the residuals, final normalization and raw logits. The [physical run](../experiments/qwen3-reference/full-sequence.md) stopped on increased swap-outs.

## 2027-01-01 · E10 compact rollout embedding lookup

The [host row selector](../crates/tetanus-cli/tests/support/rollout_embedding.rs) borrows one packed embedding payload for a rollout token. Synthetic controls cover padded source rows, the last row, repeated IDs and invalid metadata. [Prior work](prior-art.md#e10-compact-rollout-embedding-lookup--2027-01-01)

## 2027-01-01 · First-position archive replay

The [offline comparison helper](../experiments/qwen3-reference/layer-compare.md) checks two archived controls before comparing three residuals, final normalization and full logits. Synthetic checks only. No model run or parity decision.

## 2027-01-01 · Joined first block

[Joined CPU and Metal first block](../experiments/qwen3-reference/joined-zero.md) completed nine pinned M2 diagnostics. Two V cache differences reached four attention coordinates. Parity remains Unchecked.

[Pinned sequence protocol](../experiments/qwen3-reference/joined-sequence.md) records exact agreement across four schedules within each backend on M2. Cross-backend parity remains Unchecked.

[Offline attention replay](../experiments/qwen3-reference/attention-replay.md) finds that differences in stored F16 values dominate the attention difference at positions 1 and 2. Native score, softmax and accumulation errors remain jointly unresolved.

## 2027-01-01 · Offline phase receipt reduction

The [phase-v1 report](../experiments/engine/phase-report.md) preserves validated absolute samples and reconciles swap changes across and outside schedule boundaries. Synthetic controls cover both pool modes, independent identity pins, rejected stops, and inconsistent completion. No runtime samples were used.

The paired projection audit reconciles two complete All then Last worker receipts with one supervisor clock and the shared swap counter. Synthetic controls include a positive gap, reversed local clock epochs and custody failures. The offline audit does not launch either worker.

## 2027-01-01 · Pre-commit index lookups

Hypothesis. Listing required entries once keeps Git process count independent of the number of required files. In the [synthetic hook fixture](../scripts/test-pre-commit), compare a clean alternate index and an ignored staged deletion of a late required input on the parent and candidate. Count Git ls-files processes, including the separate untracked scan. Require two on success and one on missing input. Stop on a changed diagnostic, acceptance mismatch or excess count. Preserve the per-file cases. No timing, model, seed or hardware measurement.

With Git 2.54.0 (Apple Git-157) on arm64 macOS, Git Trace2 command events on the 70-path list at `cc40546` gave 71 clean and 70 late-missing invocations before batching, then 2 and 1. The late missing path was `experiments/qwen3-reference/test_run_gguf.py`. Run `scripts/test-pre-commit` to check both counts and the failure paths. The fixture keeps traces only in its disposable directory.

## 2027-01-01 · Prospective v2 swap replay

The [host receipt replay](../experiments/engine/host-replay.md) checks the opt-in 1 GiB cumulative swap limit and reports exact adjacent sample rate components. Synthetic controls include swapped performance, cap equality, and terminal evidence after a stop.

## 2027-01-01 · Offline host receipt replay

The [offline replay](../experiments/engine/host-replay.md) compares HostProbe receipts with their raw paired output and independently checks the recorded history against the prospective policy. Synthetic tests include valid, stopped and tampered controls.

## 2027-01-01 · Combined-tree CI incident

[Combined-tree checks](combined-main-ci.md) trace an Apple lint failure that passed through separate PR checks. The procedure covers known interacting PRs in an isolated checkout and records the remaining base-update race.

## 2027-01-01 · Precision at equal total bytes

[Protocol and results](../experiments/engine/budget/protocol.md). With the header, bitmap, scales, code tails and row alignment charged, mixed two-/four-bit precision won four of 12 synthetic comparisons against fixed three-bit, lost four and tied four. Six mixed allocations occupied the full budget without fill. The concentrated family flipped from a loss at width 128 to wins at widths 129 and 255.

## 2027-01-01 · Synthetic low-bit reconstruction

[Protocol and results](../experiments/engine/lowbit/protocol.md). An independent decoder verified 72 payloads and error records across ternary mean, fitted ternary, mixed and uniform four-bit layouts. Fitting improved all 18 matched ternary comparisons at the same byte count. The mixed bitmap added eight bytes without reducing error on exact ternary fixtures. At width 129, group width 64 reduced the fitted payload by 112 bytes versus group width 128 by avoiding 64 padding slots per row. The study used invented weights and assessed reconstruction and payload size.

## 2027-01-01 · Short forced CLI replay

[Registration](../experiments/engine/cli-pair.md) pairs fresh warmed processes over fixed inputs. The separate E00 gate remains failed.

## 2027-01-01 · E00 latency calibration

The [offline schedule and analysis](../experiments/engine/e00/protocol.md) check whether identical controls can exclude an apparent 10% gain in either direction. Synthetic checks cover bias, noise and pressure. The [arm collector and meter protocol](../experiments/engine/e00/collection.md) require matched receipts and nested swap counters. Startup-only increases also block readiness. The [scheduled supervisor](../experiments/engine/e00/collection.md#supervised-run) validates each arm before opening the next. Synthetic controls cover the complete schedule and immediate stop on process, receipt or counter failure. The [physical M2 series](../experiments/engine/e00/results.md) passed tg128 but failed pp512 after prompt latency drifted. Latency comparisons remain blocked. Energy still requires a qualified meter.

## 2027-01-01 · Development launcher

[Prior work](prior-art.md#checkout-launcher--2027-01-01). A symlink to [the launcher](../scripts/tetanus) should follow local source changes and stop on build failure. [The regression test](../scripts/test-launcher) builds a synthetic Rust binary, modifies its output and introduces a compile error. Require the expected output on both successful launches, preserved arguments and working directory, default and overridden model paths, then a failing exit with no stale output. Stop at any mismatch. All cases passed locally on macOS with Rust 1.101.0. No inference or performance measurement.

## 2027-01-01 · 4B allocation completed with flagged swap

[Monitored Instruct allocation](../experiments/002/memory.md) completed one
empty 1,024-position context. System swap-outs increased 92 MiB, above
the 64 MiB research stop. The two-pin preflight remains on hold.

## 2027-01-01 · Empty-context capacity diagnostic

[Instruct 1,024-position allocation](../experiments/002/allocation.md) retains the 512/64 batch settings. All 324 native token plans fit arithmetically. The physical diagnostic stopped at level-2 pressure after model load, with zero swap-out growth. Context allocation, KV and compute reservations were not measured.

## 2027-01-01 · Final aligned 4B capacity

[Instruct 768](../experiments/002/final-capacity.md) reserved 108 MiB of F16 KV. System swap-outs stayed flat through teardown, but pressure remained at warning level in the terminal sample. This closes the capacity search. The run evaluated no tokens.

## 2027-01-01 · Two-pin development preflight

[Research preflight](../experiments/002/research-pair.md) stopped during
Thinking allocation at 93.0625 MiB of cumulative system swap-outs. All
108 Instruct plans matched. The 216 Thinking plans were unattempted.
No generation or approval.

## 2027-01-01 · Instruct physical microbatch diagnostic

[Physical microbatch 64](../experiments/002/allocation.md) retains logical batch 512 and the eight allocation barriers. The diagnostic recorded 21.50 MiB of Instruct Metal compute reservation, down from 172.01 MiB at microbatch 512. Pressure reached level 2 at empty-context allocation, with zero swap-out growth. The guard stopped the run before token preparation.

## 2027-01-01 · Study 002 candidate models

[Artifact pins and engine workload](../experiments/002/models.md) cover the matched 4B systems and later capacity comparison. Only repository metadata and static memory arithmetic were checked. No download or inference.

## 2027-01-01 · 4B loader feasibility

[Read-ahead controls and native engine gaps](../experiments/002/loader-feasibility.md) identify a source-level comparison and the full-lifetime evidence needed to distinguish delayed memory pressure. Offline assessment only.

## 2027-01-01 · Study 002 loader accounting

[Instruct mapping audit](../experiments/002/loader.md) separates mapped spans from measured worker peak RSS and identifies an early pressure stop before the smaller context could be allocated. Further sizing runs remain on hold.

## 2027-01-01 · Study 002 live generation adapter

The [live adapter](../experiments/002/live/protocol.md) separates sampled thought, closure and exact-label generation in one fresh context per case. Scripted tests exercise the transitions and receipt accounting. The native bridge compiled and linked on the physical Mac without reading model files. Model execution remains pending.

## 2027-01-01 · Study 002 native vocabulary inspection

The [vocabulary-only path](../experiments/002/live/protocol.md#vocabulary-only-inspection) provides the checkpoint's native tokenizer for exact context-length inspection. Scripted checks verify the descriptor handoff and distinguish it from context allocation. The pinned bridge compiled and linked with no checkpoint reads.

## 2027-01-01 · Static GGUF inventory

[E02 layout projections](../experiments/engine/layout.md) reuse this directory to count retained rows, down-projection columns, tail padding and scales at both ternary group widths. All 1,584 matrix and group rows reconciled across three verified models and three widths each. Groups of 128 used fewer projected bytes in all nine comparisons.

[tetanus inspect](model-inspect.md) accounts for tensor elements and payload bytes on all six manifest files. The 2,723 tensor descriptors agree with GGML's reference reader on names, dimensions, types, byte counts and file offsets. The pinned files declare no routed expert counts. A synthetic fixture covers stacked expert accounting.

[E02 execution inventory](../experiments/engine/layout.md#dense-qwen3-execution-inventory) adds packed strides, physical byte reconciliation and per-step logical reads for dense Qwen3. Hand-counted synthetic tied and untied layouts passed, including independent counts for logits and KV state. No pinned model was opened for the execution report validation.

[Pinned E02 reconciliation protocol](../experiments/engine/e02/protocol.md) freezes an independent GGML directory comparison with synthetic negative controls. [The pinned Qwen3 1.7B comparison](../experiments/engine/e02/results.md) matched all 311 tensors and reconciled logical reads of 846,197,888 bytes without logits and 1,101,458,560 bytes with logits. No inference or timing was performed.

[E06 packed views](../experiments/engine/e06/packed-views.md) add checked immutable row access for F32, Q4_K and Q6_K. Synthetic checks cover padded strides, lifetime, malformed descriptors and overlapping physical ranges.

[E06 scalar row decoding](../experiments/engine/e06/row-decode.md) checks F32, Q4_K and Q6_K against exactly representable synthetic values. The decoder writes one caller-owned row at a time.

## 2027-01-01 · Can we remove recall and keep judgement?

**Design entry.** A reasoning core could be a subset of existing weights or a transferable behaviour that a different network learns. Only the first would support a claim of physical extraction. Neither implies that reasoning is independent of all learned knowledge.

We will start with invented purchase records. Changing a single clause should flip a decision without changing the arithmetic. Supplying all relevant facts directly isolates rule application. Hiding them behind tools adds retrieval and planning. Separately, real factual probes measure recall that the parent model demonstrably had.

[Study 002 factual recall and evidence recovery](../experiments/002/recall/protocol.md) separates closed-book paraphrases from single-row archive lookup. Development includes reordered and replaced evidence, missing records and shortcut baselines. Capability floors are proposals. Model results are pending.

### How much external work can we afford?

For an illustrative system, normalise the original cost per attempt to 1. Let a candidate cost 0.01 for local inference and spend an additional fraction t on tools. At equal success rates its speedup is S(t) = 1 / (0.01 + t). With different success rates multiply by candidate accuracy divided by baseline accuracy. Use elapsed time for speed or energy for efficiency, consistently.

![Analytical curve showing speedup decreasing from 100× to 10× as tool overhead rises from zero to nine percent](budget.svg)

A tool bill of just 1% of the original budget cuts 100× to 50×. This is arithmetic, not a benchmark. The first profiler must include tool costs and retries. [Curve data](budget.csv)

**Next decision.** Run the intact model through the four conditions in Study 001. If performance collapses with minimal scaffolding, diagnose the harness before removing any weights.

## 2027-01-01 · Study 002 deductive contrasts

The [deduction protocol](../experiments/002/deduction/protocol.md) separates
decisive edits from irrelevant edits and distractors across direct
deduction, directional transitivity, shared bindings, branched proofs,
local conflict and missing premises. Public calibration and development
families exercise the independent oracle and shortcut baselines. Sealed
families and checkpoint comparisons remain pending.

## 2027-01-01 · Friday review and environment

[Systems](systems.md) · [Capabilities and Cale](capabilities.md) · [Harness evidence](evaluation.md) · [Hugging Face shortlist](models.md) · [000 protocol](../experiments/000/protocol.md)

On the 8 GB Apple M2 with eight GPU cores, macOS 27.3.1, Homebrew Rust 1.101.0 and llama.cpp build 13368 (7b923e60a), the debug doctor at 3c5c051 returned the four expected squares on physical Metal. The sandbox initially hid the GPU. Runtime compilation worked without the standalone Metal compiler. This checks correctness only. No model, seed or performance run was involved.

Start the 20-pair development pilot with Qwen3-4B-Instruct-2507 Q4_K_M. Report each inline arm separately and designate guided inline as the proposed 16/20 feasibility gate before any pilot. Diagnose any minimal-arm collapse before pruning. Track SmolLM3-3B as a native near-budget competitor. For pruning, start at small cuts and check actual serialized bytes and logits before scaling. Cale and reasonprune make independent verification and held-out transfer the immediate questions. See [prior work](prior-art.md).

## 2027-01-01 · Does an extracted model know what it has lost?

Tom's hypothesis about Shonu's results: pruning may change which questions a model can answer faster than it changes its willingness to try. It could keep guessing, searching or spending tokens after useful work has stopped. Cale's scores alone cannot distinguish this from damage to reasoning. [Prior work](prior-art.md#recalibration-after-pruning--2027-01-01)

Proposed sequence: large parent → progressively prune, exploring 97–99% of routed MoE neurons only if viable → evaluate the frozen core → fine-tune for reasoning with evidence, general tool use and recognition of missing knowledge → optionally specialise for a domain. Record total bytes and active cost separately. Keep the frozen result as the extraction baseline.

First identify facts the parent reliably answers and the core misses across paraphrases. Use separate training and sealed fact families. For the same question, supply decisive evidence inline, make it available only through a tool, or make it unavailable after a definitive search. Expect a direct answer, a lookup followed by an answer, or a precise request for missing evidence. Include retained facts to catch blanket refusal. Randomise tool names and reserve an unseen domain.

Compare the frozen core, a prompt-only reminder, equal-budget reasoning/tool tuning, and the same tuning with explicit training on when to seek evidence and stop. Compare general and domain-specific variants separately. Score correct outcomes by condition, unsupported guesses, unnecessary refusals, repeated calls returning no new evidence, tokens after decisive results, and budget exhaustion. Count forced stops separately from voluntary ones. Recheck closed-book recall to detect relearning. If supplying the answer-bearing evidence directly fails to rescue performance, investigate reasoning damage before attributing failures to poor calibration. No runs yet.

## 2027-01-01 · Phase 1

The [download manifest](../experiments/baseline-models.lock) fixes three Q4_K_M artifacts by revision, length and SHA-256. See [model selection](models.md) and the [search record](prior-art.md). Keep the larger Muse Glimmer for later out-of-core work. Consider Gemma 4 E2B for a subsequent US comparison.

[Hardware protocol](../experiments/000/protocol.md) now covers validated F32 and streaming kernels, empty dispatches and bounded file reads. The physical-Mac commit hook checks the shaders before any timing.

[Inference protocol](../experiments/baseline/protocol.md) fixes llama-bench arguments and how to handle incomplete or CPU-only runs. The CLI reads model IDs and exact sizes from the manifest.

[Study 001 development fixtures](../experiments/001/development.md) exercise 18 policy flips and two missing-receipt pairs. The CLI provides isolated records, scratch and exact scoring. No model answers have been scored.

### First physical runs · 2027-01-01

[Hardware measurements](../experiments/000/results.md) show 84.51 GB/s logical matrix throughput on the GPU for 256 MiB. The file-read comparison did not isolate SSD traffic. [Warm inference measurements](../experiments/baseline/results.md) show full layer offload on all three models. System swap-outs rose during 4B execution. Start with 1.7B for harness integration, then retain the 4B parent for the planned quality study with memory monitoring. Speed alone cannot select the best model.

![Warm prompt and decode throughput](../experiments/baseline/throughput.svg)

The [E01 replay contract](../experiments/engine/e01/protocol.md) fixes synthetic IDs, batch boundaries, logits requests, cache depths and placement for matched pp512 and tg128. The offline check accepts two exact synthetic records and rejects a one-token mismatch even when both records contain it. The E01 tg128 control expects effective batch and microbatch limits of 256 from its aligned causal context. A regression derives both workloads’ limits from the pinned clamp and requested settings. The llama.cpp adapter now captures per-request receipts and environment telemetry. Offline parser tests cover complete records, CPU output placement, duplicate placement and incomplete requests. On the [physical M2](../experiments/engine/e01/readiness.md), both observed controls matched pp512 and tg128 with zero swap-out increases across all four requests. The screen establishes work identity only.

The [forced-input llama.cpp control](../experiments/engine/cli-pair/llama-replay.md) records the two timed phases and raw argmax winners for the same prompt and forced IDs on warmup and measured passes. The installed library build and synthetic controls passed. No latency or model result was collected.

## 2027-01-01 · E07 tiled prompt projection

The [dense FP32 projection](../experiments/engine/e07/protocol.md) matched all 84,516 synthetic outputs exactly on a physical Apple M2. The tiled variant uses 2,048 bytes of static threadgroup scratch. Packed weights, model parity and performance remain open. [Prior work](prior-art.md#tiled-metal-prompt-projection--2027-01-01)

The [FP32 calibration plan](../experiments/engine/e07/calibration.md) specifies seed 17 mixed magnitudes, exact cancellation and one-ULP residuals. On the physical Apple M2, all three GPU paths agreed across 16,110 comparisons. Cancellation produced large relative errors when the FP64 reference was near zero. Every FP64 verdict remains Unchecked. [Prior work](prior-art.md#dense-fp32-prompt-calibration--2027-01-01)

## 2027-01-01 · E07 four-token packed prefill

The [native packed tile protocol](../experiments/engine/e07/packed-tile.md) compares Q4_K and Q6_K projections against repeated matvec and independent exact controls. On Apple M2 all 420 tiled outputs matched both controls exactly. Throughput remains unmeasured.


[Lane-strided Q4_K and Q6_K projection](../crates/tetanus-cli/src/metal_decode/matvec.metal) reuses packed bytes across 32-column groups and specializes each live tile size while keeping the per-lane F32 addition order. The hypothesis is lower decode and tiled prefill time. Screen against repeated matvec and the independent packed fixture, then compare the fixed-input native replay against the previous shader on the same Mac. Use paired prefill and decode times and stop on a correctness, host telemetry or deadline failure. Both packed controls passed. See the [measured GPU profile and limits](handover-2027-01-01.md#one-process-gpu-profile). [Prior work](prior-art.md#lane-strided-packed-metal-projection--2027-01-01)

## 2027-01-01 · E07 bounded causal attention

On the [physical M2 exact screen](../experiments/engine/e07-attention.md#physical-exact-screen-result--2027-01-01), all 459,264 analytic outputs matched. The position-sensitive whole-prompt and chunked outputs agreed bit for bit. The [physical floating-point calibration](../experiments/engine/e07-attention.md#physical-floating-point-calibration--2027-01-01) recorded unchecked errors for 7,828 finite outputs across seven cases. The [portable validator tests](../experiments/engine/e07-attention.md#portable-tests-of-the-exact-validator--2027-01-01) reject planted causal, grouping and output-completeness failures using the same exact fixture. Model parity and performance remain open.

The [Qwen3 Metal RoPE and cache-write protocol](../experiments/engine/e07-rope.md) records the fixed geometry, absolute positions, F32 and F16 trace boundaries, and synthetic host checks. On the physical M2, chunked outputs matched the whole prompt bit for bit. All 3,072 cached keys matched the independently rounded F16 reference. Model integration remains pending. The [optional pre-cache K tap screen](../experiments/engine/e07-rope.md#physical-tap-screen--2027-01-01) matched all 5,120 full and suffix F32-to-F16 cache comparisons, with bit-identical full tapped and untapped outputs.

## 2027-01-01 · E05 and E07 validation

[Metal operator contract](../experiments/engine/metal-validation.md) and [prior work](prior-art.md#metal-dispatch-and-numerical-screens--2027-01-01). An offline comparison helper separates calibration statistics from a numerical verdict. No GPU results or floating-point tolerances yet.

## 2027-01-01 · T02 packed ternary Metal correctness screen

On the [physical M2 screen](../experiments/engine/ternary-metal.md), packed and expanded Metal kernels each matched all 147 expected outputs exactly. The Q4 and full-layer comparisons remain open. Training stays on hold.

## 2027-01-01 · Packed decode and attention numerical rules

[Preregistered E05 and E07 checks](../experiments/engine/operator-guards.md) separate exact decoding, reduction error and causal attention. The attention tolerance covers only the specified synthetic families. No development inputs or results are included.

## 2027-01-01 · E07 dense numerical preregistration

The [dense prompt rule](../experiments/engine/e07/dense-guard.md) requires each output to match ordered CPU FMA and pass a separate absolute check scaled by the sum of product magnitudes. Seed 29 remains reserved. This entry records no development results.

The host implementation exercises the ordered FP32 and compensated FP64 checks independently using hand-written controls for rounding, cancellation, invalid arithmetic and output tails. Seed 29 remains ungenerated. [Host controls](../experiments/engine/e07/dense-guard.md#host-implementation-and-controls)

## 2027-01-01 · Synthetic activation readback

[Matched engine callback comparison](../experiments/engine/e16/tap-comparison.md) uses the same synthetic prompts for dense capture and a reusable tile. All six controls agreed exactly. At width 6144 a single F32 row was smaller than the F64 summary. With three rows, direct borrowing used fewer temporary bytes than dense capture, while staging all three used more.

## 2027-01-01 · Research forward passes

The [first feed-forward slice](../experiments/engine/forward/protocol.md) streams valid post-SwiGLU products and projected rows to a callback. Synthetic checks compare intact, masked and physically compact weights against the independent F64 reference. Token inference and time per validated case remain open.

The [synthetic activation readback oracle](../experiments/engine/forward/activation-readback.md) matched all 522 planted FP64 channel means exactly from materialized FP32 traces with explicit prompt ends and row validity.

## 2027-01-01 · Synthetic Qwen3 block composition

The [offline one-token fixture](../experiments/engine/synthetic-block.md) combines a serial Metal encoding helper with independent CPU values for nine taps. Host controls cover Q4_K coordinates, named Q4_K and Q6_K bindings, grouping, cache rounding and tap diagnostics. On M2 all 30 spans matched byte-for-byte across placements. The independent K cache comparison differed and remains Unchecked.

The [three-position layer layout](../experiments/engine/forward/layer-layout.md) reserves stable cache bases, selected taps and full logits for 28 layers. Host tests check lifetimes and guarded writes across four partitions with tracing off and on.

## 2027-01-01 · Qwen3 residual and SwiGLU

[Pointwise Metal protocol](../experiments/engine/pointwise.md) covers residual addition and the gated product for the first forward pass. All 14,434 residual sums matched their rounded references on the M2. The gated product preserved a small nonzero result with a large multiplier. General numerical acceptance remains open.

## 2027-01-01 · Dense Qwen3 reference

A dependency-free Rust CPU reference using invented weights matched the independent PyTorch oracle within `2.69e-8` maximum absolute logit error. Full-sequence, prefix and cached decode agreed exactly on the fixture. The [synthetic results](../experiments/qwen3-reference/results.md) and [Qwen3-1.7B parity plan](../experiments/qwen3-reference/protocol.md) document the scope and the checks still needed for model weights. The review follow-up exercised large and mixed-magnitude activations, a strongly negative SwiGLU gate and exact per-layer cache rollback. The oracle and decode comparisons met the same tolerances.

## 2027-01-01 · T01 scalar ternary reference

[Representation and results](../experiments/engine/t01.md). All seven synthetic tests passed at e8fc081. The independent scalar path covers group sizes 64 and 128, signed codes, scale bytes, row tails and ordered dot products. No training, timing or model comparison has been performed.

### Pinned Qwen3-1.7B GGUF

On the physical 8 GiB M2, the layerwise Rust reference matched an independent GGML/PyTorch graph across all 28 layers on both registered sequences. Held-out maximum errors were `2.36e-11` for activations and `1.16e-13` for logits. Rust peak RSS was 413.8 MiB with zero system swap-outs. The separate llama.cpp CPU control matched Rust's top choice in all seven positions. [GGUF parity protocol](../experiments/qwen3-reference/protocol.md#pinned-qwen3-17b-gguf-parity--2027-01-01) · [Results](../experiments/qwen3-reference/results.md#pinned-qwen3-17b-gguf--2027-01-01) · [llama.cpp control](../experiments/qwen3-reference/runtime/results.md)

## 2027-01-01 · Qwen3 all-layer Metal supervisor

The [single-token supervisor](../experiments/qwen3-reference/all_layers.py) verifies archived CPU and F64 rows before requesting the [all-layer control](../experiments/qwen3-reference/joined-layers.md). It records swap and memory pressure around one worker invocation. Residuals at layers 0, 13 and 27, final normalization and full logits are diagnostics only. The 28-layer M2 capture and both archived controls ranked token 74592 first. Numerical parity remains Unchecked.

## 2027-01-01 · Prospective three-token observation supervisor

The [observation supervisor](../experiments/qwen3-reference/sequence_observation.py) monitors pressure and system swap from baseline through teardown, flags any increase and checks the phase log against the worker before comparing outputs. This implementation covers synthetic controls only. The historical zero-swap failure stands. No physical observation or acceptance result is recorded here.

## 2027-01-01 · Three-step greedy rollout supervisor

The [rollout supervisor](../experiments/qwen3-reference/greedy_rollout.py) verifies the frozen F64 prefix chain before dispatch. It recomputes each winner from the stored Metal F32 logits, breaking ties by lowest token ID. A disagreement with the worker or oracle stops comparison. Five numerical comparisons per position remain Unchecked. Synthetic tests only, with physical execution pending.

## 2027-01-01 · Three-token all-layer supervisor

The [Metal sequence supervisor](../experiments/qwen3-reference/layer_sequence.py) verifies the archived F64 calibration trace and receipt before dispatching one worker for `[0, 42, 42]`. The four schedules must agree within Metal. Comparisons against the three reference positions remain Unchecked. The [integrated worker protocol](../experiments/qwen3-reference/full-sequence.md) stopped before comparison after a 72.25 MiB increase in system swap-outs. The worker exited 0 and the supervisor exited 1.

## 2027-01-01 · Native conversation and replay

The [CLI controls](../experiments/engine/native-chat.md) cover user input, turn history, streamed output, reset and replay with fixed IDs. Verification and loading precede the measured calls. The [prefix reuse control](../experiments/engine/native-chat.md#exact-token-prefix-reuse) checks suffix-only dispatch and cold fallback with synthetic tokens.

## 2027-01-01 · Three greedy draws

The [greedy feedback protocol](../experiments/qwen3-reference/greedy-rollout.md) selects from all 151,936 raw F32 scores and checks the winner against an independent F64 prefix before each append. On M2 the three draws 74592, 25 and 576 matched the frozen reference. Both feedback steps ran with retained KV and zero additional system swap. Numerical parity remains Unchecked.

## 2027-01-01 · Observed 28-layer sequence

The [prospective correctness protocol](../experiments/qwen3-reference/sequence-observation.md) pairs four fresh Metal schedules with host monitoring and 23 resource snapshots. On M2 the four schedules agreed bitwise on all 480,384 values each. Swap stayed flat with one host warning sample. F64 parity remains Unchecked. The earlier zero-swap failure stands.

## 2027-01-01 · Pinned Qwen3 sequence supervisor

The [three-token supervisor](../experiments/qwen3-reference/block_sequence.py) checks four partitions of `[0, 42, 42]` for exact F32 agreement within each arm and verifies K/V cache rounding. It reports nine CPU versus Metal diagnostics per position as Unchecked. The [physical calibration](../experiments/qwen3-reference/joined-sequence.md) completed all four schedules.

## 2027-01-01 · E04 offline parity controls

The trace comparator detected transposed Q weights, shifted RoPE positions and
incorrect KV grouping at the expected stages on both synthetic token fixtures.
The [protocol](../experiments/qwen3-reference/protocol.md#e04-offline-parity-controls)
and [results](../experiments/qwen3-reference/results.md#e04-offline-parity-controls)
record the numerical bounds and the limits of the synthetic coverage.

## 2027-01-01 · E04 cached GGUF replay

Full, stepped and uneven-chunk execution matched all captured activation and
logit rows on the invented GGUF. A fresh replay on a different input also
matched its full pass. [Protocol](../experiments/qwen3-reference/protocol.md#e04-cached-gguf-replay) · [Results](../experiments/qwen3-reference/results.md#e04-cached-gguf-replay)

## 2027-01-01 · E06 dense Qwen3 descriptor

The [descriptor](model-inspect.md#dense-qwen3-descriptor) validates dense model
metadata and reports stable tensor indices in layer and role order. Synthetic
coverage includes tied and untied outputs, reordered tensors, and rejection
of malformed metadata, orientation and role tables.

## 2027-01-01 · First-token F32 operators

Synthetic checks cover independently normalized Q/K heads, identity RoPE at
position zero, ties-to-even binary16 cache encoding, contiguous GQA sharing,
and F32 residual overflow rejection. The operators are test-gated pending integration.

## 2027-01-01 · First-token CPU slice

The test-gated runner processes only token ID 0 at position 0. On a two-layer
synthetic fixture with a Q4_K tied embedding and F32 layer weights, it compares
both layer residuals, final RMS output and all vocabulary scores to the
independent F64 model. The frozen coordinate limit is
`2e-5 + 4e-4 × |reference|` to allow for F32 arithmetic and F16 value-cache
rounding. Any mismatch fails the test. A fresh invocation must reproduce every
logit exactly. This does not exercise a checkpoint or claim throughput.

## 2027-01-01 · Pinned first-token capture harness

The [release-gated protocol](../experiments/qwen3-reference/protocol.md#pinned-first-token-cpu-capture)
checks model provenance, row coverage and macOS swap and pressure diagnostics.
The [physical M2 capture](../experiments/qwen3-reference/results.md#pinned-first-token-cpu-capture--2027-01-01)
compared all 151,936 logits with archived F64 calibration row zero. Maximum
absolute logit difference was 5.43633e-4 and both rows selected token ID 74592.
System swap-outs were unchanged. Numerical parity is **Unchecked** under the
cross-precision protocol.

## 2027-01-01 · Apple bindings build time

Enabling only the Foundation and Metal APIs used by the CLI should shorten a clean build. Compare default features at e45d5b7 with restricted features on the same Mac. Run one offline `cargo check --locked --workspace --all-targets` per configuration with a fresh target directory and a populated crate cache. Keep the change only if elapsed time falls and all checks and the Metal doctor pass.

Apple M2, arm64, Homebrew rustc 1.101.0, dev profile with debug information. Cargo reported 9.05 s with defaults and 1.73 s with the feature list in this commit. GPU timing requires the Metal crate's `objc2-core-foundation` feature, which the initial build omitted. With that feature restored, `scripts/check` and `cargo run --locked -- doctor` passed, including F32 matvec and stream checksum validation. One ordered pair of local builds leaves filesystem cache effects uncontrolled and does not predict hosted runner queues.

## 2027-01-01 · Linux CI Cargo profiles

Test whether disabling debug information and incremental compilation for the Linux CI job moves job execution toward 30 seconds. Compare two manual dispatches with the same hosted runner label, workflow steps and locked dependencies. Stop after one successful treatment. Measure job completion minus start, and track queue time separately as job start minus run creation. No model, GPU or random seeds are involved.

| Hosted run | Revision | Cargo configuration | Queue (s) | Job (s) | Repository checks (s) | Apple target (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [Control](https://github.com/thomasmmarshall/tetanus/actions/runs/53153376878) | `2900544` | Defaults | 24 | 37 | 25 | 4 |
| [Trial](https://github.com/thomasmmarshall/tetanus/actions/runs/53153556010) | `be29039` | `CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_INCREMENTAL=0` | 4 | 22 | 13 | 5 |

Both runs passed on hosted `ubuntu-latest` runners. The single ordered comparison does not isolate Cargo profile effects from runner variance. The Apple target step took a second longer in the trial.

## 2027-01-01 · Synthetic forward-pass fixture

[Activation tap protocol](../experiments/engine/e16/activation.md) and [Rust API](../crates/tetanus-reference/src/activation.rs). Check prompt-weighted channel scores and dense versus gathered outputs on explicit floating-point inputs.

[Bounded activation tiles](../experiments/engine/e16/tiled-activation.md) exercise exact prompt means across tile boundaries, with explicit physical ends and padding.

## 2027-01-01 · E16 scale provenance

[Candidate contract and counterexamples](../experiments/engine/provenance.md). A down row can mix source groups even at an aligned retained width. Test whether one stored scale can preserve the selected codes before attributing differences to the runtime. Synthetic protocol only.

## 2027-01-01 · Phase 2B structured masks

The [Phase 2B protocol](../experiments/phase2b/protocol.md) specifies matched-width random, magnitude, activation and differential SwiGLU masks at 5%, 10%, 20%, 25% and 40%. Use Qwen3.5-0.8B for instrumentation and gate the Qwen3-4B comparison on the intact parent's Study 001 pilot. Keep calibration, development and sealed test families separate.

The Rust planner consumes aggregate scores and returns one ordered keep list per layer. Synthetic checks cover width rounding, seeded random masks, score direction and matching rows and columns across the three SwiGLU projections. Physical compaction, model accuracy and model timing remain unmeasured. [Prior work](prior-art.md#phase-2b-structured-swiglu-masks--2027-01-01)

A [synthetic held-out check](../experiments/phase2b/synthetic-activation.md) derives activations from fixed SwiGLU weights and compares matched-width masks. The activation-ranked mask reduced the normalized squared residual from 520 to 122 on matched rows. The shifted rows reversed the comparison, with residuals of 10 for magnitude and 6728 for activation.

## 2027-01-01 · US model extension

[Protocol](../experiments/baseline/us-protocol.md) · [Pinned files](../experiments/baseline-models.lock). Test IBM Granite and Google Gemma with the original warm Metal workloads. Meta Muse Glimmer exceeds physical memory even at IQ2_XXS, so use a separate bounded CPU mapping test.

[Measured extension](../experiments/baseline/results.md#us-extension--2027-01-01). Granite and Gemma sustained 31.53 and 40.96 decode tokens/s. Gemma had variable prompt speed and increased system swap-outs. Muse completed a separate CPU capacity probe at 0.0474 tokens/s. No task accuracy was measured.

## 2027-01-01 · Phase 2A

[Development pilot](../experiments/001/pilot.md) freezes the feasibility threshold and matched intact-model conditions before pruning.

[Five intact profiles and data](../experiments/001/results.md) · 840 episodes on the M2. No model solved a full pair. Qwen3 4B missed the 16/20 guided inline threshold, so pause pruning and diagnose the response interface. System swap-outs rose on Qwen3 4B and Granite.

[Citation and arithmetic preregistration](../experiments/001/citation.md) · The [format diagnostic](../experiments/001/diagnostics-results.md) recovered schema validity but solved zero of 20 pairs. A scripted rehearsal covers 56 synthetic episodes. The [physical M2 run](../experiments/001/citation-results.md) gained one strict pair out of six with the worksheet, with or without citation guidance. Neither absent pair passed.

[Citation telemetry](../experiments/001/citation-telemetry.md) checks the verified manifest entry and execution controls. Synthetic tests cover zero and increasing swap counts, counter failures and aborted runs. No inference or memory measurement.

The [retrospective decision audit](../experiments/001/reasoning-audit.md) found 29 invoice omissions and one receipt omission. Policy wording plus receipt presence determines every decision in these fixtures. The strict gate is unchanged.

The [integrated runner](../experiments/001/citation-runner.md) completed the 56 scripted episodes offline and stopped on an injected backend failure. The subsequent model run completed with no swap-out increase.

The [citation episode adapter](../experiments/001/citation_adapter.py) reuses the pilot turn loop and starts a fresh Rust tool session per episode. Offline checks compare raw replies, tool isolation and budget failures with scripted backends. No model or performance measurements.

## 2027-01-01 · Streaming terminal Markdown

**Smoke check design.** With build 13368 (7b923e60a) and manifest-verified Qwen3.5-0.8B, send two synthetic prompts through the picker, then use `/exit`. Use the same prompts in a plain-text control run. The pass conditions are visible output before the reply is complete, a second prompt, a clean exit, and ordinary Markdown characters and indentation surviving display. Synthetic unit cases independently check read boundaries, UTF-8, and terminal control characters. Stop at the first failed condition and diagnose the stream or model. This checks display behavior without timing inference or evaluating answer quality. [Prior work](prior-art.md#streaming-terminal-markdown--2027-01-01)

**Smoke check result.** On the physical Apple M2, macOS 27.3.1 and Rust 1.101.0, the default styled output, `NO_COLOR=1`, and `TETANUS_CHAT_NATIVE=1` each completed both turns and exited successfully. The styled case displayed heading, list and fenced-code styles while keeping the Markdown text and indentation. Each run had a zero system swap-out page delta. The first styled run exposed the backend prompt and first reply arriving on the same stdout line even though the terminal echoed the user's newline separately. A renderer regression test now covers that boundary. No inference timing or model quality claim is made.

Independent review found that an unterminated code fence could style subsequent turns as code and that a shorter fence could close a longer one. The original checks covered only completed three-character fences. Synthetic regression cases now cover a canceled turn and four-character fences with short or suffixed closers. A physical Mac rerun interrupted generation inside an open code block, styled the next reply's heading, and exited cleanly. System swap-outs rose by 13,120 pages during that run.

## 2027-01-01 · Rust and Metal inference programme

[Design and model priorities](engine.md) · [Agent assignments](../experiments/engine/tasks.md) · [Comparison protocol](../experiments/engine/protocol.md) · [Search record](prior-art.md#model-specific-metal-inference--2027-01-01)

Planning only. Start with Qwen3 1.7B and distinguish runtime gains, physical weight compaction and task outcomes. The register identifies parallel work, shared fixtures and exclusive physical measurements. Keep llama.cpp as the per-model control. No new engine results or adoption decisions.

**[Ternary reasoning core](../experiments/engine/ternary.md).** T01–T04 test whether the retained MLP can be trained for packed ternary execution. Screen the hardware first, then compare matched students, mixed precision and whole decisions per joule. [Ternary references](prior-art.md#ternary-core-on-apple-silicon--2027-01-01)

### E05 · Packed GGUF decode correctness

On the [physical M2 screen](../experiments/engine/e05/protocol.md#physical-metal-results--2027-01-01), the Q4_K and Q6_K Metal kernels each matched all 126 synthetic scalar outputs exactly. The separate materialized FP32 control matched the same outputs. Calibration, real-model parity and timing remain open.

The [E05 floating-point calibration](../experiments/engine/e05/float-results.md) records 152 aggregate rows on the physical M2. Both GPU paths returned exact zeros on the zero-input and exact-cancellation controls. Some near-cancellation cases rounded to zero despite a nonzero F64 reference. Development tolerances remain open.

The [offline packing fault controls](../experiments/engine/e05/float-calibration.md#host-packing-fault-controls) exercised Q4_K scale/minimum high bits and Q6_K high-plane and signed-scale bits through the calibration fixture writer. All four planted faults changed only the targeted probe as expected.

The [E05 embedding lookup](../experiments/engine/e05/embeddings.md) expands selected Q4_K and Q6_K rows in token order into a contiguous F32 GPU buffer. All 25,600 selected values matched independent GGML results bit for bit on the physical M2.

The [serial packed prefill control](../experiments/engine/e05/serial-prefill.md) applies the same packed projection to each token row in one compute encoder. All 420 synthetic outputs matched the independent scalar control exactly on Apple M2, including partial token tiles.

The [synthetic three-token block sequence](../experiments/engine/forward/block-sequence.md) applies the same checked operators to [0,42,42] with explicit absolute positions and full-capacity cache bindings. On the physical M2, all three split schedules matched the full three-token dispatch bit-for-bit across all 30 named spans. This checks partition equivalence on the synthetic fixture.

The [final output operator](../experiments/engine/forward/layer-output.md) applies RMSNorm to the active final block rows and projects every token to 151,936 raw logits. Positive device coverage is reserved for the all-layer parity check. A separate host-tested policy normalizes all active rows and selects only absolute position two for projection in the existing output layout.

The [physical optional F32 rotated K screen](../experiments/engine/forward/block-sequence-key-tap.md#physical-trace-screen--2027-01-01) preserved all common output bytes with tracing enabled and matched every named span across the three split schedules. All 3,072 F16 key-cache values matched same-source rounding. The three F64 rotation diagnostics remain Unchecked.

### Qwen3 FP32 Metal RMSNorm

The [RMSNorm protocol](../experiments/engine/rms-norm.md) covers both token-wide rows and separate Q and K head rows before RoPE. The baseline uses one SIMD group per row with no global or threadgroup scratch. The physical M2 screen recorded 20,718 finite outputs. Maximum absolute error against FP64 was 2.54e-7. General acceptance remains open. [Prior work](prior-art.md#qwen3-metal-rmsnorm--2027-01-01)

### E08 · Scratch memory across GPU completion boundaries

The [synthetic protocol](../experiments/engine/e08/protocol.md) compares dedicated offsets with reuse after the last scheduled and pending GPU accesses. The planner charges conversion copies and KV capacity before allocating scratch. Six host correctness tests passed. Reuse reduced simulated scratch by 96.53% and increased median planning time from 995 to 4,543 ns per call. Physical memory use remains unmeasured.

### E16 · Synthetic SwiGLU compaction

The [synthetic protocol](../experiments/engine/e16/protocol.md) fixes intermediate coordinates and compares physically compact f64 projections against a dense activation mask. Fixtures cover unchanged, group removal, ragged, seeded and reordered selections. All five fixtures passed. The separate packed ternary fixture reduced its down-projection payload from 108 to 72 bytes and preserved group scales, tail padding and projection outputs. Incompatible groups were rejected. Model correctness and runtime cost remain unmeasured. [Prior work](prior-art.md#synthetic-swiglu-compaction--2027-01-01)

### E16 · Exact ternary scales after regrouping

All five [synthetic scale controls](../experiments/engine/provenance.md#synthetic-result) passed at group sizes 64 and 128. Conflicts identified the first pair of incompatible source scales. Equal-scale and zero-code controls preserved decoded values even when the whole-block copy rejected the coordinate order.

## 2027-01-01 · Instruct verification cache diagnostic

[Cache control and backend sampling](../experiments/002/allocation.md) isolate the verification read and record backend initialization separately from native model open. The admitted Instruct run remained at normal pressure through load, then stopped at empty-context allocation with pressure level 2 and +2,968 swap-out pages. It produced no token plans or approval.

## 2027-01-01 · Study 002 matched 4B development run registration

The [registration](../experiments/002/registration.md) fixes the 324-cell development
plan, caps, sweep order, scorer denominators and abort criteria. The associated
[JSON](../experiments/002/registration.json) pins raw split exports and the candidate
manifest. The token preflight and model run remain pending.

## 2027-01-01 · Study 002 matched outcome report

The [independent outcome report](../experiments/002/outcomes.py) joins a completed
324-cell development ledger to the public generators' scoring exports. It preserves
family, variant and paired counts, signed proof depths and shortcut controls. Review
the scripted checks with `python3 -B experiments/002/test_outcomes.py`. The
fixtures exercise aggregation before checkpoint execution.

## 2027-01-01 · Study 002 physical dispatch

[Launch controls](../experiments/002/execution.md) separate a no-decode token preflight from the 324-cell development run. Synthetic checks cover blocked order, approval drift, worker failure and swap accounting. The [physical preflight](../experiments/002/execution.md#2027-01-01-physical-preflight--stopped-at-post-load-pressure-guard) stopped after the first checkpoint loaded when host pressure rose from 1 to 2. Swap-out delta was zero. All 324 cells were unexecuted.

## 2027-01-01 · Study 002 allocation diagnostic

[Instruct allocation barriers](../experiments/002/allocation.md) separate verification, native load and empty-context lifetime. The physical probe stopped after verified Instruct load and before context allocation. Pressure rose from 1 to 2 and swap-out delta was zero. The worker was killed and joined. No token plans, generation or approvals.

## 2027-01-01 · Study 002 integrated rehearsal

[Development assembly](../experiments/002/integration.md) joins 24 logic and 84 word prompts with independent keys. A scripted two-arm rehearsal preserved the registered pair denominators and caught an inverted control. No checkpoint generation.

## 2027-01-01 · Inline terminal Markdown

Hypothesis: bounded line parsing can style mixed LLM output without altering copied source or stalling the prompt. Compare synthetic UTF-8 replies in styled and plain modes, including one-byte reads. Require byte equality after removing renderer escapes, expected style spans, prompt visibility before the next read and bounded pending text. Stop on any mismatch. No model, seed, calibration or performance measurement. [Search](prior-art.md#inline-terminal-markdown--2027-01-01)

All ten renderer tests passed on Apple M2 with the locked debug test profile, including a one-byte mixed reply, EOF without newline, literal delimiters and bounded lookahead. Plain mode retained the source. No inference run.

## 2027-01-01 · Study 001 format, arithmetic and retrieval diagnostics

[Preregistered comparisons](../experiments/001/diagnostics-protocol.md) · [Prior work](prior-art.md#format-arithmetic-and-retrieval-diagnostics--2027-01-01)

Compare free and grammar-constrained decoding, independently add policy-neutral arithmetic, and test whether a worked exchange improves verified invoice reads and exact copying. Repeat the strict 20-pair guided inline feasibility gate on fresh development families with only the grammar enabled.

[Measured diagnostics](../experiments/001/diagnostics-results.md) · 104 episodes on the M2. The grammar raised strict schema validity from 0/16 to 16/16 on matched prompts. A worked tool example raised verified invoice read-and-copy success from 0/8 to 8/8. Supplied arithmetic yielded no fully correct pair. The fresh grammar-only feasibility gate stayed at 0/20 against a threshold of 16/20. Evidence was the most frequent field failure. System swap-outs increased. Pruning remains paused.

## 2027-01-01 · Study 002 checkpoint and token preflight

The optional Darwin verification mode bypasses read caching during the checkpoint hash and restores it before native loading. Synthetic controls cover descriptor continuity and failure handling. Physical memory effects are unmeasured. [Prior work](prior-art.md#darwin-checkpoint-verification-cache-control--2027-01-01)

The [preflight protocol](../experiments/002/preflight/protocol.md) checks both fixed-mode checkpoint identities, native single-user prompt boundaries, exact final choice paths and context reserves. Synthetic controls exercise rejection paths. Native preflight is pending. [Prior work](prior-art.md#fixed-mode-checkpoint-and-token-preflight--2027-01-01)

## 2027-01-01 · Study 002 development token inventory

The [vocabulary-only inventory](../experiments/002/inventory.md) checks exact native rendered lengths across the complete 324-cell development roster. Its 1024 and 1536 capacity comparisons include each arm’s full generation reserve. All 324 native token plans fit both capacities arithmetically, with a maximum requirement of 732 tokens. The vocabulary-only run had zero swap-out growth. Physical context fit is untested. [Prior work](prior-art.md#exact-development-token-inventory--2027-01-01)

The [offline context budget audit](../experiments/002/context-budget-audit.md) checks histogram integrity, coverage and complete prompt fit against the registered reserves. Its independent check of the complete inventory found all 324 cells fit within 1,024 positions without prompt truncation, with at least 292 positions to spare.

## 2027-01-01 · Study 002 output reservation

[Single-output amendment](../experiments/002/output-reserve.md) limits reserved output rows to the one full-vocabulary row requested per batch. A C fixture checks all 512 possible chunk widths. The physical Instruct compute reservation fell from 324.76 to 172.01 MiB. The preflight stopped at pressure level 2 and +1,532 swap-out pages before any of the 324 cells.

## 2027-01-01 · Native CLI vocabulary bridge

[Qwen3 1.7B bridge](../crates/tetanus-cli/src/chat_vocab.rs) renders prior
user and assistant turns and disables thinking on the new turn. A local
llama.cpp helper handles vocabulary operations only. Synthetic tests check
multi-turn boundaries, EOG handling and split UTF-8. No inference measurement.

## 2027-01-01 · Study 002 tokenizer boundaries

[Offline vocabulary controls](../experiments/002/live/token-parity.md) compare
exact synthetic encodings, decoded bytes and the full termination mask.
No real tokenizer or model acceptance.

## 2027-01-01 · Study 002 native replay

[Offline controls](../experiments/002/live/replay.md) specify synthetic forced IDs, raw row choices, template boundaries and exact budget stops. No engine or model results.

## 2027-01-01 · Study 002 matched Qwen3 harness

The [offline harness protocol](../experiments/002/harness/protocol.md) pairs development prompts, answer constraints and final budgets across checkpoint-appropriate templates. The synthetic fixtures cover cap transitions, context exhaustion during forced closure, incomplete answers, artifact identity and fail-closed receipts. No model execution or model-quality results. [Prior work](prior-art.md#matched-qwen3-reasoning-budget-harness--2027-01-01)

## 2027-01-01 · Citation aggregate checks

[Study 001 citation protocol](../experiments/001/citation.md) defines the 56-episode schedule and paired contrasts. The [offline report](../experiments/001/citation_report.py) validates saved episode rows, regrades raw replies with the Rust scorer and emits aggregate JSON. Synthetic tests cover forced stops, schema failures, receipt-present requests for missing information, row integrity and physical episode accounting. No model run.

## 2027-01-01 · E17 synthetic representation costs

The [offline ledger](../experiments/engine/e17.md) compares matched masked, compact and 128-aligned compact SwiGLU shapes using invented coordinates. At G64 the 65-channel compact down projection uses 3,456 packed bytes with or without channel alignment. The extra slots move from group tails into channel padding. In the same fixture alignment expands the gate and up projections and raises the total from 8,136 to 12,672 bytes. One compact down group spans different parent scale groups. That group needs a compatibility check before a lossless copy. No runtime or quality evidence.

The [native K-block extension](../experiments/engine/e17.md#native-k-block-padding-protocol--2027-01-01) charges physical 256-input blocks for Q4_K and Q6_K. At hidden width 256 the compact down payload stays flat through 256 retained channels and doubles at 257. The same 512 physical columns cover both the compact 257 and channel-aligned 384 widths. The aligned arm adds gate and up rows. The ledger also tracks zeroed F32 input lanes and parent block mixing.

## 2027-01-01 · Persistent Metal session

The [single-sequence session](../crates/tetanus-cli/src/inspect/metal_zero/session.rs)
borrows verified Qwen3 1.7B bytes for embedding rows, uploads the 28 layers
once, and appends at most 32 tokens per command. Only the final input
position of a request produces logits. Reset invalidates the prefix by
returning the cursor to zero. Host checks cover bounds and cache origins.
Model correctness and speed require separate physical checks.

## 2027-01-01 · E10 three-position Metal feedback

The [all-layer adapter](../crates/tetanus-cli/src/inspect/metal_zero/all_layers.rs) can now expose a completed position's full logits to a caller and fetch the selected packed row for the next position. The synthetic check covers two replacements and a terminal selection. Only the initial token coincides by construction with the earlier forced calibration. Physical execution, selection policy and forced-prefix comparisons require a separate supervised worker.

## 2027-01-01 · E10 all-layer binding provenance

The [host-only checks](../experiments/engine/forward/layer-provenance.md) verify that bound activation spans come from the intended layer and active chunk. The regressions exercise cross-layer cache swaps and stale residual inputs with legal shapes and disjoint spans.

The [native CLI startup check](../experiments/engine/native-chat.md#startup-correction) records the first memory stop and the helper handshake regression.

## 2027-01-01 · Installed chat and battery replay

[Session handover](handover-2027-01-01.md) · [Matched replay measurements](../experiments/engine/cli-pair/battery.csv) · [Four-token tile replay](../experiments/engine/cli-pair/battery-tile.csv)

The [four-token prompt integration](../experiments/engine/cli-pair.md#four-token-prompt-integration) reuses the exact-screened packed kernels for native CLI prefill.

[Shared-image startup](../experiments/engine/native-chat.md#shared-image-startup) removes duplicate weight storage before repeating the tiled CLI smoke.

[Packed arithmetic and chat prefix reuse](../experiments/engine/cli-pair.md#packed-arithmetic-and-chat-prefix-reuse)

[Native shared image cache control](../experiments/engine/native-chat.md#streaming-the-shared-image)

[Spaced startup control](../experiments/engine/native-chat.md#spaced-startup-control)

[M2 projection diagnosis and raw controls](../experiments/engine/cli-pair/projection.md)

[Native session kernel selection](../experiments/engine/cli-pair/candidates.md)

[Latest paired replay and next steps](handover-2027-01-01.md#latest-matched-replay) · [12 pairs](../experiments/engine/cli-pair/battery-next.csv)

[Sequential native replay gates](../experiments/engine/cli-pair/ratchet.md)

[SIMD-group prompt gate](../experiments/engine/cli-pair/ratchet.md#2-simd-group-prompt-multiplication)

[Vocabulary head gate](../experiments/engine/cli-pair/ratchet.md#3-q6_k-vocabulary-head)

[Gate and up fusion](../experiments/engine/cli-pair/ratchet.md#4-gate-and-up-fusion)

[Load-time weight interleave](../experiments/engine/cli-pair/ratchet.md#5-load-time-weight-interleave)

[Final 1,024-position battery comparison](handover-2027-01-01.md#latest-matched-replay) · [Raw pairs](../experiments/engine/cli-pair/release.csv)
