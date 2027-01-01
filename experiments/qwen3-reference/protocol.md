# Dense Qwen3 reference validation

## Synthetic development check · 2027-01-01

**Hypothesis.** A scalar Rust implementation of dense, tied-embedding Qwen3 matches logits from a CPU tensor calculation on deterministic invented weights. A fresh full-sequence pass and incremental decode agree at every position.

Use two layers, hidden width 6, four query heads and two KV heads of width 4, MLP width 7, vocabulary 9, context limit 5, RMS epsilon `1e-6` and RoPE theta 16. Use fixed coordinates and salts to generate binary fractions for parameters, with distinct learned scale vectors for Q and K. There is no random seed. Evaluate token IDs `[3, 1, 8, 3, 0]`, comparing all next-token logits from unpadded input. The four-token prefix tests an axis-length collision with the four query heads. Keep the test in development data. Calibration and sealed task cases are outside this check.

Use the independent CPU tensor graph as the numerical control. Compare the Rust full sequence against it, compare the separate four-token prefix against its rows, compare sequential and chunked cache updates against the full sequence, and verify an invalid request leaves decode state reusable. Require finite outputs. Stop on any element outside `3e-6` absolute error against the independent oracle, which allows FP32 RoPE rounding, or `1e-12` absolute error for comparisons within Rust. Record maximum absolute errors and the argmax per position. No latency or throughput will be measured.

### Numerical regression checks

Review identified two finite edge cases outside the fixture's weight range and an error path that could retain one cache entry without changing zero-valued retry outputs. Test a one-dimensional residual with identity normalization scales and a `1e200` embedding. Test a one-dimensional SwiGLU block with gate activation `-710` and a large up projection against analytical logits. Test the isolated gated product at `-800` against an independent log-domain calculation. Verify that every layer has the exact committed length immediately after failure partway through a chunk, then compare retry logits with a clean full sequence. Stop on a relative error above `1e-12` for the large embedding or isolated product, an absolute error above `1e-12` for the one-dimensional SwiGLU logit, or any cache-length or retry mismatch. Retain the original synthetic oracle controls and tolerances.

Also test a mixed-magnitude embedding row `[1e170, 1e-170]` with learned final norm weights `[0, 1e170]`, zero residual projections and tied output row `[0, 1e170]`. The normalized second coordinate before learned scaling falls below F64 range, but the expected final logits are `[0, sqrt(2)]`. Require the first logit to be exactly zero, the second within `1e-12` absolute error, and the full and cached paths to agree. Test the fallback ordering separately with a subnormal input and a learned scale whose ratio to RMS overflows, using an exactly representable power of two as the reciprocal RMS control.

## Architecture and layout

Weights are flat row-major matrices with output rows and input columns, as in `torch.nn.Linear`. For per-row activation `x`, `RMS(x,w) = w ⊙ x / sqrt(mean(x²) + eps)`. Normalize the input to each attention block then compute bias-free Q, K and V. Reshape Q and K into heads and apply a shared learned scale vector per projection over the head dimension before RoPE. In head width `d`, rotate coordinates `i` and `i+d/2` by `p × theta^(-2i/d)` at absolute position `p`. The cache stores rotated keys and unrotated values. Map query head `h` to KV head `floor(h / (n_q/n_kv))` and use scores `dot(q,k)/sqrt(d)` with a softmax over positions `0..=p`. Apply the output projection and add the first residual. Normalize again, apply `down(SiLU(gate(x)) ⊙ up(x))`, and add the second residual. Apply the final norm and the shared token embedding matrix for next-token logits.

## Future Qwen3-1.7B full-precision parity gate

1. Freeze separate text-free token fixtures before comparison. Use disjoint calibration and held-out development fixtures for tolerances and pass criteria. Cover short and multi-token prefills, stepped and chunked decode, repeated IDs, IDs near the vocabulary boundary and a longer sequence that rotates at multiple frequencies. Keep sealed research evaluation closed.
2. Pin the exact upstream safetensors revision, hashes, lengths, config, and Transformers/PyTorch versions before loading. Verify the model files against a manifest. The [Qwen 1.7B config](https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/config.json) declares 28 layers, hidden width 2048, 16 query heads, eight KV heads, head width 128, MLP width 6144, vocabulary 151936, context 32768, theta 1000000, RMS epsilon `1e-6` and tied embeddings. Validate all names and dimensions once a loader exists. Record any materializing casts and memory use. Full F64 weights alone require more than the 8 GB M2 can hold. Use a larger-memory host for the scalar checkpoint control or validate selected layers with bounded weight staging. Run an eager Transformers control on the same token IDs and weights and make dtype and accumulation conventions explicit. Keep full-precision and low-precision controls separate.
3. Compare normalized Q/K before and after RoPE, attention outputs, residuals and final logits on selected early and late positions. Report max and RMS absolute error, argmax, top-k agreement and top-two margin. Check identical prefixes with cached and uncached execution. Set numeric tolerances from the calibration runs before opening held-out fixtures. Stop and localize the first divergence if a registered check fails. A top-1 match alone does not clear the gate.
4. Treat the [pinned baseline GGUF](../baseline-models.lock) as a separate Q4_K_M runtime control. The GGUF study below establishes loader and tensor-layout parity and compares the same quantized file against the pinned llama.cpp build. Compare against the full-precision model separately to measure quantization error. Record manifest verification, physical machine, versions, flags, commit, tokens and system swap-out deltas around every real-model timing run. Keep raw diagnostics and model files local.

The synthetic check covers causal dense Qwen3 without a tokenizer, generation loop, file loader, batched sequences, sliding windows, RoPE scaling, quantization or Metal. It establishes neither checkpoint parity nor performance.

## Pinned Qwen3-1.7B GGUF parity · 2027-01-01

**Hypothesis.** On the physical 8 GiB Apple M2, bounded Rust CPU weight loading completes a 28-layer Qwen3-1.7B pass and matches an independent GGML-dequantized PyTorch CPU graph. Hold the GGUF bytes, token row order, shape, stored normalizer epsilon, RoPE and causal mask fixed. Within each implementation, decode original F32, Q4_K and Q6_K blocks to F32 values, then widen to F64 for the graph. No activation quantization is applied in this pair. The independent implementations use Rust scalar reductions and PyTorch CPU F64 tensor ops, respectively.

The [manifest](../baseline-models.lock) fixes the GGUF revision, size and digest. The header declares 28 layers, hidden width 2048, MLP width 6144, 16 query heads and eight KV heads of width 128, context 40,960, vocabulary 151,936, theta 1,000,000 and F32 RMS epsilon `9.999999974752427e-7`. The GGUF stores the input embeddings as Q4_K and explicit output weights as Q6_K. Load the input rows by token ID and use `output.weight` for the logits. Retain only one transformer layer's weights in Rust at a time, and process the output in tiles of at most 256 rows. The oracle decodes matrix rows in tiles of at most 512. Both commands verify the length and SHA-256 before inference and accept at most 16 input IDs.

For calibration, use `[0, 42, 42]`. For held-out development, use `[151935, 271, 0, 271]`. The first sequence includes a repeated ID. The second includes the highest ID and a non-adjacent repetition. The token IDs are fixed and there is no seed. The same probe records every activation coordinate of each token at blocks 0, 13 and 27 for per-head normalized Q and K before and after RoPE, the projected attention before its residual addition, and the outgoing residual after SwiGLU. It also records the final normalized hidden states and all 151,936 logits at every input position. Sealed evaluation remains closed.

Require each trace independently to contain the registered token IDs, all 19 named activation matrices at their registered widths, and 151,936 logits for every input row. Then compare finite values, maximum and RMS absolute errors per matrix, every row's argmax and top-10 overlap, and top-two margins. Stop on any missing or non-finite value, argmax disagreement, incomplete top-10 overlap, or maximum absolute activation or logit error above `1e-8` in calibration. Before executing held-out development, write its per-group tolerance `min(1e-8, max(1e-10, 20 × calibration max absolute error))`, separately for all activations and for logits. Apply the same other pass conditions. In a failure, retain the per-matrix and worst coordinate diagnostics locally.

Run the two programs sequentially in an exclusive physical-Mac slot, with the Rust binary built in the Cargo release profile and the oracle using one PyTorch CPU thread. On each of the four forwards record `vm_stat` snapshots before and after, and process peak RSS from `/usr/bin/time -l`. Stop if either resource measurement is unavailable, if a counter resets or if a process exceeds 1 GiB resident memory. Flag any positive system swap-out delta with its process window and page size. These are numerical and resource observations. They do not measure steady-state performance, full-precision checkpoint parity, native Metal, or task quality.

From a trusted checkout using Python with PyTorch and a trusted GGML 1.4 shared library:

```sh
cargo build --release --locked -p tetanus-reference --example qwen3_gguf
/usr/bin/python3 -B experiments/qwen3-reference/run_gguf.py \
    --model "$TETANUS_MODELS_DIR/qwen3-1.7b.gguf" \
    --ggml "$(brew --prefix ggml)/lib/libggml-base.dylib" \
    --rust-exe target/release/examples/qwen3_gguf \
    --output-dir runs/qwen3-reference
```

The output directory must be new. Review the per-matrix aggregate results before publication and keep full local outputs and diagnostics under `runs/`. The [native llama.cpp comparison](runtime/protocol.md) applies separate arithmetic and reports descriptive logit metrics.

### E04 offline parity controls

The trace comparator should accept the clean synthetic fixture and reject each
of three shape-preserving faults at its registered stage. Use the same two
ordered token fixtures as the pinned probe, with invented activations and no
model weights. Keep the reference rows independent of candidate construction.
The transpose must first fail at Q normalization, an absolute RoPE position
shift must first fail after rotation, and modulo KV grouping must first fail
at attention. Stop at the first unexplained disagreement. No sealed inputs,
timing or random seed is involved.

Test the coordinate rule `|candidate - reference| ≤ atol + rtol × |reference|`.
Freeze synthetic test bounds before running the fixtures. Use `(1e-8, 1e-8)`
for F64 and `(1e-5, 1e-5)` for F32 in these controls. Keep the historical GGUF
F64 absolute-only gate. Future F32 or mixed-precision GGUF candidates require
their own calibration runs before evaluating development rows.

### E04 cached GGUF replay

A layerwise cached pass should produce identical token IDs, activation rows, and
logits to the existing full pass. Use the invented two-layer F32 GGUF with
nonzero attention output. Replay `[0, 3, 0, 5]` as one chunk, single-token steps,
and uneven chunks `[1, 2, 1]`. A repeated ID must have distinct attention after
its history changes. Replay `[5, 0, 3]` in a fresh invocation with chunks
`[2, 1]` and verify exact agreement with its full pass. Invalid partitions must
fail before the model is opened. Stop on any mismatch. No downloaded weights,
random seed, timing, or sealed inputs are involved.

The example's optional `--chunks` argument selects the cached trace path.
The schedule is layerwise, with a fresh cache per layer and invocation. It
tests history and absolute position across chunk boundaries while retaining
one decoded layer at a time. The independent PyTorch oracle remains unchanged.

### Pinned first-token CPU capture

After explicit user release and a physical Apple Silicon correctness slot, run
one fresh token ID 0 at absolute position 0 using the locked Qwen3-1.7B GGUF.
The test builds in the release profile, verifies the exact resident bytes
before decoding, and writes 28-layer execution taps for residuals 0, 13 and 27,
final RMS output, and all 151,936 unnormalized logits. No warmup or timing.
Memory diagnostics bracket the worker even on failure. Stop on invalid
provenance, missing or nonfinite coordinates, swap-out increases, or less than
10% memory free at either observation. This does not enforce a memory cap.

From the harness checkout, set the absolute trusted model directory and use a
new output directory beneath the checkout's ignored `runs/`:

```sh
TETANUS_MODELS_DIR="$model_directory" python3 -B experiments/qwen3-reference/first_token.py \
  --released --output-dir runs/first-token-cpu-01 \
  --reference "$calibration_trace" --reference-verification "$calibration_verification"
```

The archived F64 calibration trace and verification receipt are optional and
must come from the same oracle run and be supplied together. The harness checks
registered calibration trace coverage, model provenance and finite numeric row
zero before building or launching the worker. Its receipt hashes describe the
exact bytes parsed from both archive files. Differences only
localize disagreement. The candidate uses F32 arithmetic and F16 value-cache
rounding, so the existing F64 numerical gate does not apply and parity is
reported as `Unchecked`. Keep all raw artifacts local. No model run is recorded
for the harness implementation.
