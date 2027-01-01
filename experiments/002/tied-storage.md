# Study 002 · Tied 4B embedding and output storage

One immutable packed table can serve token lookup and full-vocabulary
projection when a verified Qwen3 GGUF omits `output.weight`. This is a
source-level assessment for the future native engine. The [loader
audit](loader.md) and [map ledger](map-accounting.md) do not establish a
second physical copy in the existing loader. The [run hold and memory
gates](loader-feasibility.md) still apply.

## Resolve the two roles from the verified directory

The [pinned Qwen3 loader](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/src/models/qwen3.cpp#L13-L23)
uses an explicit `output.weight` when present. Otherwise it requests
`token_embd.weight` again with `TENSOR_DUPLICATED`. That flag permits a
second logical tensor binding. The allocation path determines whether
the binding has separate storage.

For each [checkpoint](models.md), verify the manifest and parse the
directory from the same opened file. When the output is absent and the
architecture permits the fallback, resolve both roles to the same
checked tensor index and backing range. Preserve an explicit output
tensor and its own encoding even when the dimensions match the
embedding or the training model tied the weights. Some GGUF converters
materialize output weights at a different precision. Reject unsupported
overlap, encoding or layout. See [vLLM Metal's GGUF notes](https://github.com/vllm-project/vllm-metal/blob/main/docs/gguf.md).

For Q6_K at width 2,560, one row occupies `(2560 / 256) × 210 = 2100`
bytes. The 151,936 rows occupy 319,065,600 bytes. Both operations must
agree on the packed encoding, vocabulary row order, block layout and
byte stride. Lookup dequantizes selected rows while projection computes
all 151,936 logits from the same packed rows. Bind the weights read-only
and keep mutable outputs disjoint.

The [Rust inventory](../../crates/tetanus-cli/src/inspect/execution.rs)
already resolves the absent-output fallback for accounting. The
[current all-layer binding](../../crates/tetanus-cli/src/inspect/metal_zero/layers.rs)
is pinned to the separate Q4_K embedding and Q6_K output of the 1.7B
diagnostic. If that copied-upload design were extended to tied 4B
with compact embedding uploads, binding the gather to the packed
projection table would remove only those uploads, 2,100 payload bytes
per distinct row uploaded. Removing 319,065,600 independently allocated
bytes would require evidence of an actual second full table.

## Own the backing through completion

An open file descriptor pins file identity across pathname replacement.
The contents must also remain immutable over verification and every
CPU and GPU access. A read-only mapping limits writes through that
mapping. Concurrent external writes or truncation still violate the
backing's contract.

Where the backend supports a shared host-pointer view, use one verified
read-only mapping as the backing for both roles. Validate the platform
requirements for enclosing alignment and extent, tensor-relative
offsets, buffer limits, and checked bounds before binding. Retain the
mapping and the GPU resources until submitted work completes. Track a
copied or repacked fallback as independent storage, with its extent and
lifetime. A full retained file vector plus a full set of copied device
weights is a separate allocation design.

Report logical binding lengths, file-offset unions and page-rounded
unions per backing identity, independent allocations, and their
lifetimes separately. The historical CPU and Metal mapped totals cannot
determine physical residency or pressure relief. A future comparison
would preserve the full logits and existing pressure and swap stops
through load, first use, decode and teardown. This audit used published
repository evidence and source only.
