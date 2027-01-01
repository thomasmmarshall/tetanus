# Forced-input llama.cpp control

## Protocol

Hypothesis. The pinned llama.cpp library can replay the same explicit prompt
and fifteen forced token IDs as the paired engine, emitting sixteen
independently selected winners in both the warmup and measured pass. The
comparison uses raw finite logits, including EOG, with lowest-ID ties. Each
pass resets KV before timing. Prefill times 32-token batches through the last
prompt row's argmax, and decode times fifteen forced single-token steps through
their argmax. Synchronize before output access. Exclude setup, reset and
serialization. Retain separately measured prefill and decode nanoseconds and
all winners in the local output. Stop on malformed input, unavailable Metal,
runtime mismatch, decode error, missing or nonfinite logits, or output error.

Use only invented token IDs and logits in the offline controls. Check exact
argument counts and ranges, context fit including forced input, a lowest-ID
tie, and nonfinite rejection even when the invalid channel would lose. Compile
the control against the installed pinned headers and library. No model opens,
hardware jobs, latency claim or RNG in this implementation check.

## Build and evidence

On native macOS arm64 the following commands compiled the control against the
installed pinned llama.cpp 1.2.0 and GGML 1.4.0 and ran the library-independent
C++17 fixture. The pin is llama.cpp commit `7b923e60af99239b876f33c192b736623ab573cf`,
build 13368. No actual replay was launched.

```sh
out=$(mktemp -d)
c++ -std=c++17 -O3 -Wall -Wextra -Werror \
  $(pkg-config --cflags llama ggml) experiments/engine/cli-pair/llama_replay.cpp \
  $(pkg-config --libs llama ggml) -o "$out/llama-replay"
c++ -std=c++17 -Wall -Wextra -Werror \
  experiments/engine/cli-pair/test_llama_replay.cpp -o "$out/test"
"$out/test"
```

The runtime requests only the Metal device, all GPU layers, F16 K and V,
one sequence and one output, flash attention disabled, 32 batch and microbatch,
and four threads. The caller must verify the model and library pins and supply
the exact input lists. Results are emitted as two flushed JSON lines.
