# Tetanus

*An unfortunate consequence of combining Rust and Metal.*

How small can a language model become while still working out what to look up, using evidence correctly and noticing when a task is impossible?

Tetanus is a research project for an 8 GB Apple M2. Our first application is reconciling invoices against orders, receipts and changing purchasing rules. A correct answer requires the right decision, amount and source records.

**Status** · Phase 1 tooling and development fixtures. Task accuracy has yet to be measured.

## Three questions

1. **Inference.** How few bytes must cross from storage into RAM, and from RAM into compute, for each correct decision?
2. **Representation.** Which weights deserve high precision? Can we fetch refinements only when the answer depends on them?
3. **Capability extraction.** Can structured pruning separate factual recall from the ability to reason over supplied evidence? Can a smaller student learn that behaviour independently?

Start with the [research log](docs/index.md), [prior work](docs/prior-art.md) and [first experiment](experiments/001/protocol.md). The intended implementation is Rust and Metal. Use existing engines as controls. Optimise lower down when profiles show why.

The long-term target is 100× more correct decisions per joule at matched quality. Always report the reference system, task distribution, model changes and total cost of tools alongside any speedup.

## Development

On Apple Silicon with Apple's command-line tools and Homebrew, install Rust and the reference engine with `brew install rust llama.cpp`. With rustup instead, include rustfmt and Clippy. Review the tracked hooks before enabling them.

```sh
git config --local core.hooksPath .githooks
scripts/check
cargo run --locked -- doctor
llama-cli --list-devices
```

The doctor command compiles Metal source at runtime and checks four GPU results on the CPU. No offline Metal compiler or model weights are needed. If the GPU is invisible in a sandbox, verify on the physical Mac with GPU access. A missing device fails the check.

Pre-commit checks staged whitespace, rejects unstaged build changes, runs the CI checks, and runs the GPU check for build changes on macOS. CI checks tracked file paths, formatting, Clippy and locked tests on Linux and macOS. Hosted machines do not provide performance evidence. The path guard cannot detect secrets embedded in ordinary source files. Review staged content before pushing.

## Phase 1 commands

From the repository root, use the release profile for timing. Run the hardware and inference measurements sequentially on AC power with other compute workloads idle.

```sh
scripts/models fetch  # downloads 4.31 GB once
scripts/models verify
cargo build --release --locked
target/release/tetanus models list
target/release/tetanus doctor
target/release/tetanus hardware
target/release/tetanus benchmark qwen3.5-0.8b
target/release/tetanus benchmark qwen3-1.7b
target/release/tetanus benchmark qwen3-4b
target/release/tetanus evaluate self-check
target/release/tetanus evaluate case 1 a inline checklist
```

The [hardware controls](experiments/000/protocol.md) emit CSV. The [inference baseline](experiments/baseline/protocol.md) emits llama-bench JSON. Keep verbose diagnostics on stderr local. The [invoice harness](experiments/001/development.md) generates development cases and scores answers independently of the inference speed tests.
