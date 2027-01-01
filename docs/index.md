# Tetanus · Research log

[Prior work](prior-art.md) · [Study 001](../experiments/001/protocol.md)

## 2027-01-01 · Can we remove recall and keep judgement?

**Design entry.** A reasoning core could be a subset of existing weights or a transferable behaviour that a different network learns. Only the first would support a claim of physical extraction. Neither implies that reasoning is independent of all learned knowledge.

We will start with invented purchase records. Changing a single clause should flip a decision without changing the arithmetic. Supplying all relevant facts directly isolates rule application. Hiding them behind tools adds retrieval and planning. Separately, real factual probes measure recall that the parent model demonstrably had.

### How much external work can we afford?

For an illustrative system, normalise the original cost per attempt to 1. Let a candidate cost 0.01 for local inference and spend an additional fraction t on tools. At equal success rates its speedup is S(t) = 1 / (0.01 + t). With different success rates multiply by candidate accuracy divided by baseline accuracy. Use elapsed time for speed or energy for efficiency, consistently.

![Analytical curve showing speedup decreasing from 100× to 10× as tool overhead rises from zero to nine percent](budget.svg)

A tool bill of just 1% of the original budget cuts 100× to 50×. This is arithmetic, not a benchmark. The first profiler must include tool costs and retries. [Curve data](budget.csv)

**Next decision.** Run the intact model through the four conditions in Study 001. If performance collapses with minimal scaffolding, diagnose the harness before removing any weights.

## 2027-01-01 · Friday review and environment

[Systems](systems.md) · [Capabilities and Cale](capabilities.md) · [Harness evidence](evaluation.md) · [Hugging Face shortlist](models.md) · [000 protocol](../experiments/000/protocol.md)

On the 8 GB Apple M2 with eight GPU cores, macOS 27.3.1, Homebrew Rust 1.101.0 and llama.cpp build 13368 (7b923e60a), the debug doctor at 3c5c051 returned the four expected squares on physical Metal. The sandbox initially hid the GPU. Runtime compilation worked without the standalone Metal compiler. This checks correctness only. No model, seed or performance run was involved.

Start the 20-pair development pilot with Qwen3-4B-Instruct-2507 Q4_K_M. Report each inline arm separately and designate guided inline as the proposed 16/20 feasibility gate before any pilot. Diagnose any minimal-arm collapse before pruning. Track SmolLM3-3B as a native near-budget competitor. For pruning, start at small cuts and check actual serialized bytes and logits before scaling. Cale and reasonprune make independent verification and held-out transfer the immediate questions. See [prior work](prior-art.md).
