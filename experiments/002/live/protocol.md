# Study 002 native live adapter

The [matched harness](../harness/protocol.md) supplies the comparison hypothesis,
matched controls, decision metric and stop conditions. This adapter executes one
registered cell. Only the 4B Instruct-2507 and Thinking-2507 checkpoints belong
to this implementation. Keep development and sealed evaluations separate.

Python owns checkpoint verification, preparation, receipt accounting and the
phase policy. The C bridge uses the pinned llama.cpp public header and functions
for context allocation, batched prompt processing, single-token decode and
greedy selection directly on native logits. This preserves one KV history
through the phase transition and avoids copying a full vocabulary row across
the language boundary at each token. The [numerical control
bridge](../../qwen3-reference/runtime/probe.c) supplies the native API precedent.
The native adapter has no runtime bindings to the independent answer keys.

## Preparation and setup

Build in a private local directory with the checked-in helper:

```sh
PYTHONPATH=experiments/002 python3 -B -c \
    'from pathlib import Path; from live.native import compile_shim; import sys; compile_shim(Path(sys.argv[1]))' \
    "$private_runtime_dir/shim.dylib"
```

The helper checks llama.cpp build 13368 at `7b923e60a`, llama pkg-config
version 1.2.0 and GGML 1.4.0 before compiling with
`clang -std=c11 -O2 -Wall -Wextra -Werror -dynamiclib`. The loader rechecks the
linked llama version. Use the trusted local toolchain, resolved library and
backend installation from the run registration. Treat the dylib as executable
code and supply its path from the private build directory. The C bridge consumes
the verified open model descriptor through a temporary duplicate, with no model
path lookup. Template bytes from the loaded model must hash to the pin. Keep
the verified file stable for the lifetime of the mmap-backed session.

`open_model(library_path, verified, RuntimeSettings())` owns initialization
and teardown. Allocate one session per checkpoint block. `validate_prepared`
checks answer paths and the phase delimiter without allocating a context.
Model loading and token preparation have no forward pass. Optional
`session.validate_context_capacity()` creates and frees a context with zero
decodes. The registered settings request 2,048 context positions, batches and
microbatches of 512, four threads and one sequence. The context uses F16 KV and
disabled flash attention. The Metal mode selects `MTL0` and requests all
layers with KQV and operator offload enabled. Use the native log to establish
effective placement. The runtime verifies the context capacity, batch sizes
and thread counts and reports them as effective settings after allocation.

## Vocabulary-only inspection

`open_vocabulary(library_path, verified, settings)` opens the verified file
descriptor with the pinned native vocabulary-only mode. The native loader
reads metadata and vocabulary and skips its tensor-loading path. This entry
point selects no compute devices, initializes no backend and exposes no
context or decode methods. It verifies the loaded template fingerprint and
vocabulary size. The pinned loader skips training hyperparameters in this
mode, so the bridge reads the verified GGUF's scalar context-length metadata.
A vocabulary session can attest native token IDs and lengths. Physical context
capacity, execution and memory validation still require the separate live path.

## Phase and stop semantics

A cell decodes its full prepared prompt from absolute position zero in a new
context. Greedy selection chooses the lowest token ID at a tie. The matched
case seed is validated and recorded. Greedy decoding consumes no random draws.

- Thinking greedily samples from non-EOG candidates. The verified
  single-token `</think>` ends thought and enters the final phase. A sampled
  delimiter counts as boundary work. Upon exhausting the reasoning budget,
  the adapter inserts the same verified token atomically. The insertion
  continues the existing KV history. Failure to fit the closure records the
  required closure count and zero inserted tokens.
- Instruct enters the final phase directly. At every final step the native
  sampler considers only the legal outgoing token IDs for the current
  canonical label prefix. The registered EOG token becomes eligible at a
  complete label. A prefix shared with a longer label can still extend. Only
  sampling that EOG completes an answer. In either phase, a nonfinite logit
  for any eligible token aborts generation instead of dropping the token.
- Prompt, sampled reasoning, delimiter and final token counts use
  disjoint categories. Final count includes the sampled EOG. Terminal sampled
  tokens may require no additional decode when the cell stops, so sampled
  token counts are not counts of executed decode calls. Wall time covers the
  adapter call from preparation through context release. The outer runner
  owns process and cell swap sampling, model verification and load time.

Offline fake tests cover interrupted closure, cap transitions, exact label and
EOG handling, context and token exhaustion, early EOG rejection in thought,
and fresh contexts across matched cells. The pinned bridge compiled and linked
locally without a model. Physical preflight and inference require separate
approval.
