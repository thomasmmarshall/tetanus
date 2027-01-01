# Local inference baseline protocol

Frozen on 2027-01-01 before timing. This is a development measurement for Study 001.

## Hypothesis and controls

On the physical study Mac, each of the three intact Q4_K_M models will complete the two synthetic inference workloads with Metal GPU offload. Our directional hypothesis is that smaller weight files will have higher token-generation throughput at zero starting context. Prompt throughput is descriptive. Model family, architecture and quantizer provenance vary, so the results cannot isolate the effect of model size.

Run on the physical Mac used for Study 001, with AC power and ordinary thermal settings. Run models sequentially in ascending file size. Use one fresh llama-bench process per model, one sequence at depth zero, four CPU threads, batch 2,048, microbatch 512, F16 KV, automatic flash attention, and all eligible layers offloaded. Keep native warmup enabled. Pin the llama.cpp build for the whole series. Verify effective device and layer offload in verbose diagnostics. Record conditions and interruptions, including foreground or background GPU workloads when known.

The binary constructs synthetic token IDs with its C library's default `std::rand()` stream. The benchmark code exposes no seed flag in the pinned build. The three models draw from their own vocabularies. This baseline uses no calibration material, prompts from development tasks, or sealed evaluation records. [llama-bench source at 7b923e60a](https://raw.githubusercontent.com/ggml-org/llama.cpp/7b923e60a/tools/llama-bench/llama-bench.cpp)

## Workloads and metrics

- `pp512` is a 512-token prompt-processing test with no output generation.
- `tg128` is a 128-token serial decode test with no preceding prompt. The benchmark supplies synthetic token IDs.
- In each workload, sample throughput is `1e9 × token count / duration in ns`. Report the mean and sample standard deviation of five throughput samples. Retain the original JSON with all measured sample durations, throughput samples, hardware and backend metadata, and benchmark build ID. Record model repository, revision, SHA-256, actual file size, host hardware, OS version, power and thermal conditions, and build flags or package provenance alongside results.
- These workloads time warmed model execution. Report cold load, end-to-end latency, memory, energy and task quality separately if measured in a later experiment.

## Stop condition

Attempt one process for each model and stop after five measured samples per workload per model. If the process fails, lacks the required Metal offload, or produces an interrupted or incomplete series, record the condition and exclude the affected samples from the Metal aggregate. Document any rerun and its reason. Do not tune settings or increase repetitions based on observed throughput.

From the repository root, put the pinned GGUF files at the paths shown by `cargo run --locked -- models list`. Run `cargo run --locked -- doctor` on the physical Mac before measuring. Capture benchmark diagnostics locally and check layer offload before reviewing any result for Git.

    cargo run --locked -- benchmark qwen3.5-0.8b > /tmp/tetanus-qwen3.5-0.8b.json 2> /tmp/tetanus-qwen3.5-0.8b.log
    cargo run --locked -- benchmark qwen3-1.7b > /tmp/tetanus-qwen3-1.7b.json 2> /tmp/tetanus-qwen3-1.7b.log
    cargo run --locked -- benchmark qwen3-4b > /tmp/tetanus-qwen3-4b.json 2> /tmp/tetanus-qwen3-4b.log
