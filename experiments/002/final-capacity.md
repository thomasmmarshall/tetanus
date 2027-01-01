# Instruct-memory768-v1 · 2027-01-01

Final capacity step. Hypothesis: an empty 768-position Instruct context
allocates 108 MiB of F16 KV and completes within the shared memory limits.
Record actual settings, native buffers, RSS at each barrier, system
pressure and cumulative and rolling swap-out deltas through teardown.
Do not adjust any limit or try another capacity after this observation.

## Eligibility before dispatch

The [vocabulary inventory](inventory.md) covered 108 complete development
prompts for each arm. Rechecked every retained cell against its arm and
reserve, all 324 unique keys, and the [published histogram](prompt-lengths.json).
Its canonical SHA-256 remains
`2181d0a0222c1ed496828cc4e5639020878ca00f21b8bbde8e40aa6d1d117278`.
The offline test expands all bins and verifies exact headroom without
reading private records. No truncation, prompt selection or sealed inputs.

| Arm | Prompt max | Thought | Boundary | Final | Required | Spare |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Instruct | 201 | 0 | 0 | 16 | 217 | 551 |
| Thinking-128 | 203 | 128 | 1 | 16 | 348 | 420 |
| Thinking-512 | 203 | 512 | 1 | 16 | 732 | 36 |

Prompt counts include each native template. The thought delimiter 151668
occupies one position whether sampled or forced. The final budget includes
151645 even though the terminal token is never appended. No valid path
needs a spare decode slot. Exact label paths and their end token were
checked in the inventory.

The [pinned constructor](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/src/llama-context.cpp#L363-L451)
rounds context to 256. One sequence needs at least
`ceil(732 / 256) × 256 = 768`. The logical batch of 512 fits, and
the 64 microbatch divides both capacities. The shim requires exact total
and per-sequence capacities, batch settings and thread counts. The
worker separately checks the reported runtime. The 2,048-position
matched study and original diagnostic remain separate. Reproduce
the prior memory observation only from its recorded revision.

## Frozen protocol

Change only requested context from the [1,024 control](memory.md) at
`d93bb6f084f71911e0a9cfe3f8940b5f58727ac2`. Retain that protocol's
M2 8 GiB host, Instruct artifact and template pins, descriptor verification,
toolchain, four threads, seed 20270101, single output and eight barriers.
No Thinking load, prompts, inference or approval. Require all barriers,
runtime checks, zero worker and parent exits, complete terminal evidence
and no [memory policy](../engine/memory-policy.md) stop.

Apply the same 180 s monotonic deadline, 1 s cadence, 2 s probe bound,
3 s maximum gap and synchronous barrier samples. Require normal baseline.
Abort on critical pressure, 3 s sustained warning, invalid or missing
telemetry, reset, unresponsiveness, cancellation or deadline. Stop at
128 MiB trailing 10 s or 256 MiB cumulative. Flag every swap increase.
Retain the first failure, kill and join on abort and preserve the final
sample. Keep the slot until teardown is confirmed. No retry.

The prediction is `768 × 36 × 8 × 128 × 2 × 2 = 113246208` bytes.
A 36 MiB reduction in reservation cannot be subtracted from the previous
92 MiB of system swap to predict this run. Background activity, residency
and load transients can differ. Even a clean result below 64 MiB would
only support considering a separately registered and reviewed research
preflight. Any increase of at least 64 MiB keeps that preflight on hold.

Reserve five exclusive minutes including setup. Obtain a fresh direct
grant for the exact merged SHA and a clean dedicated checkout. Execute once.

```sh
python3 -B experiments/002/memory.py --protocol instruct-memory768-v1 --models "$MODELS" --released-commit "$SHA" --mac-slot-granted
```
