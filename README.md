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

Pre-commit checks staged whitespace, rejects unstaged build changes, runs the CI checks, and runs the GPU check for build changes on macOS. Pull request CI runs the repository checks on Linux and cross-checks and lints the Apple Silicon target without linking. Hosted macOS CI runs native tests after relevant changes land on `main`, or when started manually. Native failures can therefore surface after merge. Hosted machines do not provide performance evidence. The path guard cannot detect secrets embedded in ordinary source files. Review staged content before pushing.

The required `Codex code review` check passes when the trusted bot reports a completed, clean code review for the current commit. Security review is paused. The gate refreshes on bot comment updates and checks pending or missing results on a schedule. If the bot summary is current and the check is stale, refresh it with `gh workflow run codex-reviews.yml --ref main -f pull_request=PR_NUMBER`. If the PR base changed, open a new PR directly against `main` with a new head commit.

## Run from a development checkout

For a CLI that tracks a trusted local checkout, put an absolute symlink on your `PATH`. Run these commands from the repository root. Choose a free destination ahead of any installed copy.

```sh
mkdir -p "$HOME/.local/bin"
ln -s "$PWD/scripts/tetanus" "$HOME/.local/bin/tetanus"
export PATH="$HOME/.local/bin:$PATH"
command -v tetanus
```

Keep that PATH setting in your shell configuration. Each launch asks Cargo to build the locked release for this Mac, reusing unchanged artifacts. Build errors stop the launch. The launcher uses this checkout's `models/` by default and respects `TETANUS_MODELS_DIR`. It follows local edits and branch switches. It never pulls from GitHub. Use the standalone install below instead if you want a fixed snapshot.

## Terminal chat

On macOS, install Rust and llama.cpp with Homebrew. From the repository root, run the following commands. Skip `cargo install` when using the development symlink.

```sh
brew install rust llama.cpp
scripts/models fetch
cargo install --locked --path crates/tetanus-cli
export TETANUS_MODELS_DIR="$(pwd)/models"
tetanus
```

Put Cargo's binary directory (usually `$HOME/.cargo/bin`) on your `PATH` if needed. Keep the absolute `TETANUS_MODELS_DIR` in your shell configuration to run chat from other directories. Chat, model listing and inspection, benchmarks and the download and verification scripts share this setting. Without the environment variable, chat looks in `models/` under the current directory.

Use ↑/↓ and Enter to choose llama.cpp, then select a downloaded model. The custom Tetanus engine is planned. Press Esc or q to exit either picker. Inside chat, use llama.cpp's `/exit` command. The launcher uses the model's chat template in offline mode with a 4,096-token context and dedicated reasoning mode disabled for direct replies. For pinned models of 8 GB or more, it asks before starting CPU-only chat with memory-mapped weights. The picker checks file sizes against the manifest. Run `scripts/models verify` to check the file hashes.

Chat streams replies and highlights headings, lists, quotes, task boxes, emphasis, bold, strikethrough, inline code, Markdown links and table pipes. Fenced code gets lightweight keyword and string highlighting. Links are visual only. Tables retain their original spacing. A pending span or code line can wait until the newline or roughly 1 KiB. Formatting can stop at those boundaries. Markdown characters and code indentation stay available when you copy the reply. Set `NO_COLOR=1` for plain text or `TETANUS_CHAT_NATIVE=1` for llama.cpp's own terminal UI with advanced line editing and completion. The default chat display uses basic terminal input.

## Phase 1 commands

From the repository root, use the release profile for timing. Run the hardware and inference measurements sequentially on AC power with other compute workloads idle.

```sh
scripts/models fetch  # all six text models, 20.26 GB including Muse
scripts/models verify
cargo build --release --locked
target/release/tetanus models list
target/release/tetanus doctor
target/release/tetanus hardware
target/release/tetanus benchmark qwen3.5-0.8b
target/release/tetanus benchmark qwen3-1.7b
target/release/tetanus benchmark qwen3-4b
target/release/tetanus benchmark granite-4.1-3b
target/release/tetanus benchmark gemma-4-e2b
target/release/tetanus benchmark muse-glimmer-30b  # separate CPU capacity probe
target/release/tetanus evaluate self-check
target/release/tetanus evaluate case 1 a inline checklist
```

The [hardware controls](experiments/000/protocol.md) emit CSV. The [inference baseline](experiments/baseline/protocol.md) emits llama-bench JSON. Keep verbose diagnostics on stderr local. The [invoice harness](experiments/001/development.md) generates development cases and scores answers independently of the inference speed tests.

## Model inspection

Run `tetanus inspect qwen3-4b` to see tensor shapes and encodings, stored parameter and byte distributions by layer, and any declared expert layout. The command reads local GGUF metadata and works without an inference engine. See the [report fields and manifest comparisons](docs/model-inspect.md).
