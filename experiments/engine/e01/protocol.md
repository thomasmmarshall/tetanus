# E01 · Matched replay contract

Frozen on 2027-01-01 for the synthetic development workloads pp512 and tg128. The hypothesis is that two independent executions of the pinned llama.cpp control can report identical work against [the manifest](replay.json). Require exact agreement with the frozen input and effective settings in both records, and require rejection of one changed input token. Stop on the first mismatch, incomplete execution, unknown placement or silent fallback. The offline check uses synthetic records and collects no measurements.

## Work to execute

Use the Qwen3-1.7B Q4_K_M [pinned artifact](../../baseline-models.lock) and llama.cpp build 13368 at `7b923e60a`. The requested llama.cpp settings in the manifest apply only to the control. The historical CLI spells full offload as `--n-gpu-layers -1`. Both engines must report effective F16 key and value cache, flash attention enabled, Metal placement for each of the 28 transformer layers and the output projection, and Metal KV cache. Input embedding lookup and other host work may differ. Layer placement alone does not show where every operator ran.

Use sequence 0 and a fresh, empty context for each execution. pp512 submits one batch of 512 tokens, positions 0–511, requesting logits at position 511. tg128 submits 128 one-token batches, positions 0–127, requesting logits each time and synchronizing before the next step. Each workload ends after its fixed token count and final synchronization. No tokenization, added BOS, sampling, EOS-based stopping, KV reuse, or eviction. No prompts or sealed data are used. Decode after a nonempty prefix requires a separate registered extension.

The two seeds and widths are in the manifest. Before each ID, update the unsigned state as `s = (1664525 × s + 1013904223) mod 2^32` and take `(s >> 16) mod 32768`. The high special-token range is outside this synthetic stream. SHA-256 covers each expanded workload object serialized as sorted-key compact ASCII JSON without a trailing newline. Counts and expected digests are tested [offline](test_replay.py).

## Evidence and gate

Run from the repository root:

```sh
python3 -B experiments/engine/e01/check_replay.py expand
python3 -B experiments/engine/e01/check_replay.py summary
python3 -B experiments/engine/e01/test_replay.py
```

`expand` shows the record format and exact work contract. Real adapters must record the IDs, positions, sequence and logits flags at submission, completed batch counts and actual cache depths at each boundary, effective context and placement, and actual termination. Use the engine's observed state or diagnostics for effective fields. Record llama.cpp identity, build and revision in the separate `control` object. For each workload record observed decode and batch thread counts and the effective context batch and microbatch limits. With the pinned requested settings these limits are 512 and 512 for pp512, and 256 and 256 for tg128. These limits follow the pinned causal context clamp before context padding. E01 requests already-aligned contexts of 512 and 256. [Pinned source](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/src/llama-context.cpp#L327-L330). Copying the expected record cannot establish execution. Keep the build provenance, requested settings, raw diagnostics, and model verification evidence alongside the records locally.

Compare two independently collected records with `check_replay.py check FIRST.json SECOND.json`. The validator checks both against the frozen contract and exports per-workload hashes and counts only if both match. The common workload digests exclude the llama.cpp-specific fields. The offline check also rejects a pp512 control with a 256-token microbatch limit even if every submitted token and batch boundary matches. The offline negative control flips the low bit of the ID at tg128 position 17 while preserving all other fields. It must fail even if both supplied records contain the same changed ID.

Two [observed control records](readiness.md) passed. The Tetanus replay adapter remains pending. Before any live inference, obtain a Mac slot and verify the model bytes and SHA-256. Capture system swap-out deltas around each execution, including warmups, and flag any increase. Use E00 before timing. The [historical baseline](../../baseline/protocol.md) generates its own IDs and remains a separate result.

## Local llama.cpp adapter

After a slot is granted, invoke `python3 -B experiments/engine/e01/adapter.py NEW_LOCAL_DIR --model VERIFIED_GGUF --workload pp512 --requests 6`. Use a separate process and output directory for tg128 and for every arm. The launcher verifies the open GGUF descriptor and pinned Homebrew build provenance before launching. The native adapter loads the weights once and initializes one fresh context per request. It captures submitted rows, cache ranges and effective context settings using the C API and derives effective placement, KV types and flash attention from pinned diagnostics.

Each `receipt-N.json` contains one workload in each workload map. `requests.jsonl` records wall nanoseconds from batch assembly through synchronized decode, system swap counters, page size, current and peak physical footprint, and arm process peak RSS. Positive swap deltas are flagged. `environment.jsonl` records request-boundary pressure, thermal states, monotonic timestamps and the child PID. The first request can be designated a warmup by the enclosing protocol. Context initialization and receipt serialization fall outside the request timer. Keep raw adapter stdout and diagnostics, failed entries and all receipts local. The launcher validates each completed receipt before authorizing the next request. A failed or interrupted arm exits nonzero and retains the outer swap-counter bracket where readable. The outer bracket includes model startup for request zero and is recorded separately from the native per-request counters. Positive deltas in either bracket are flagged. To accept a receipt and authorize the next request, the launcher requires both outer samples, the same page size as the native samples, and an outer counter range that encloses the native range. If any condition fails, keep available telemetry with failed status and stop the arm. The layer-placement check permits the known input-embedding-only CPU buffer fallback and rejects a fallback involving any other tensor. See the [four-request readiness screen](readiness.md).
