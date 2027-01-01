# Tetanus

*An unfortunate consequence of combining Rust and Metal.*

**How much of a language model can we remove before it stops reasoning with the facts we give it?**

Tetanus is a research project on an 8 GB Apple M2. We want to find out whether a smaller model can forget facts, recover them from records and still make the right decision when the rules change.

We build the experiments and the inference engine together. The experiments tell us which behaviours survive a change to the weights. We use Rust and Metal to inspect the computation and measure what a smaller model actually saves.

[M2 chat results and next steps](docs/handover-2027-01-01.md) · [Research log](docs/index.md) · [Engine design](docs/engine.md) · [Run locally](docs/running.md) · [Prior work](docs/prior-art.md)

On the [latest M2 replay](docs/handover-2027-01-01.md#latest-matched-replay), Tetanus reached 31.67 decode tokens/s and llama.cpp reached 62.60. Both chose the same tokens on this short fixed input.

## Chat on Apple Silicon

With the [CLI and pinned Qwen3 1.7B weights installed](docs/running.md#terminal-chat), run `tetanus chat` or choose **Tetanus · Qwen3 1.7B (Metal)** in the `tetanus` picker. Ask a follow-up, type `/reset` for a new conversation or `/exit` to quit. Rust and Metal perform inference locally. A vocabulary-only helper handles tokenization and text decoding.

## One invoice, two answers

A supplier bills for 13 units at £86.83 each. The order authorises all 13, but the receipt confirms only 12. The invoice, order and receipt stay fixed. Change one policy clause and the correct payment changes.

| Policy | Release now | Hold |
| --- | ---: | ---: |
| Pay for confirmed units | £1,041.96 | £86.83 |
| Wait for the entire order | £0.00 | £1,128.79 |

The model sees each version in a fresh session. To pass the pair, it must get both decisions right, calculate the amounts and cite the right records. If the receipt is missing, it must ask for it.

### Try the pair

From the repository root with a current Rust toolchain, run the following commands. No model weights or GPU are required.

```sh
cargo run --locked -- evaluate self-check
cargo run --locked -- evaluate case 1 a inline checklist
cargo run --locked -- evaluate case 1 b inline checklist
```

The first command checks 20 development pairs. The next two print the prompts above. Compare record `D557` in each. These commands exercise the [evaluation harness](experiments/001/development.md) without asking a model to answer.

## What the experiment taught us

**We haven't isolated a reasoning core.** In [Study 001](experiments/001/diagnostics-results.md), Qwen3 4B Instruct produced 40 well-formed replies but passed **0 of 20 pairs**. We required 16 before trying to prune the model. The most frequent failure was incomplete or incorrect evidence, affecting 28 replies.

A [follow-up study](experiments/001/citation-results.md) exposed a weakness in the task itself. In a [retrospective audit](experiments/001/reasoning-audit.md), checking the first verb of the policy and whether a receipt was present was enough to predict all 16 decision labels in the eight follow-up pairs. Even perfect decisions on these cases would leave open whether the model had compared the quantities.

[Study 002](experiments/002/deduction/protocol.md) tackles this problem with invented rules and facts. It tests whether an answer changes when a decisive fact changes and stays put when an irrelevant fact changes. The invoice task remains a check on whether those abilities work together in a practical setting.

## What would count as a reasoning core?

We want to see three things happen in the **same smaller model**.

1. It recalls fewer facts from memory.
2. It recovers the answers when given the missing evidence.
3. It still applies unfamiliar rules correctly, including when the evidence is insufficient.

We would compare targeted removal against random removal at the same layer widths, magnitude pruning and a smaller native model. If random removal works just as well, ordinary redundancy could explain the result. The [study design](experiments/001/protocol.md) and [review of related work](docs/capabilities.md) describe the controls and the limits of that inference.

## Why build an engine?

A researcher testing thousands of variations of a prompt might need a few intermediate activations and one set of final scores. Generating a chat reply does extra work. We want to run just the computation each experiment needs and check the result against an independent reference.

| Question | Evidence so far |
| --- | --- |
| What does a forward pass read? | [Qwen3 1.7B inventory](experiments/engine/e02/results.md) matched GGML on all 311 tensors. Computing vocabulary scores adds about 255 MB of logical weight reads per token. Actual memory traffic depends on the hardware and implementation. |
| Do smaller representations always help? | At equal byte budgets, [mixed two- and four-bit weights](experiments/engine/budget/protocol.md) beat uniform three-bit weights in four synthetic comparisons, lost four and tied four. Packing overhead matters. |
| Can we trust the GPU arithmetic? | Physical M2 tests cover [packed decode](experiments/engine/e05/float-results.md), [prompt projection](experiments/engine/e07/calibration.md) and [causal attention](experiments/engine/e07-attention.md). The reports separate exact checks from measured floating-point errors. |

The picker also offers llama.cpp as a separate inference backend. See the [replay controls](experiments/engine/native-chat.md) for matched prompts and forced tokens. Its [first performance milestone](docs/engine.md) is a numerically correct Qwen3 1.7B session reaching 90% of matched llama.cpp throughput on both prompt processing and generation.

The long-term target is **100× more correct decisions per joule** at matched quality, including the cost of tools. We have yet to demonstrate either target.

## Run or contribute

- **Use the CLI.** The [local guide](docs/running.md) covers installation, chat, hardware checks and benchmarks. The full baseline download is about 20 GB.
- **Explore a model.** The [GGUF inspector](docs/model-inspect.md) reads local tensor metadata without loading a model for inference.
- **Reproduce a result.** Start with the [research log](docs/index.md). Follow the linked protocol for the model revision, controls, raw aggregates and limitations.
- **Make a change.** Read the [working agreements](AGENTS.md) and [security policy](SECURITY.md). Keep weights and private traces local.
