# Study 002 · Why the smaller context remains untested

**Hold further sizing runs.** The 1,024-position diagnostic stopped after
native model open. It never allocated a context. A smaller KV cache cannot
reduce work that precedes its creation. This is an offline audit of existing
[allocation records](allocation.md), [token counts](inventory.md) and the
[pinned artifacts](candidates.lock). No model access, new physical run or
host setting change was needed.

## Measured boundaries on the 8 GiB M2

All rows below use the same Instruct checkpoint, 37/37 reported layers
offloaded, one output, F16 KV requested, a 512 logical batch and the
descriptor-scoped cache policy. The last two use physical microbatch 64.
See the allocation records for full SHAs, native flags and barrier data.

| Commit | Context requested | First warning | Peak worker RSS at load, bytes | MTL0 compute, MiB | KV, MiB | System swap-out delta, 16 KiB pages |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 45d2c3b | 2,048 | allocated | 2,417,049,600 | 172.01 | 288 | +2,968 |
| 69f7606 | 2,048 | allocated | 2,382,807,040 | 21.50 | 288 | 0 |
| b032e9c | 1,024 | loaded | 2,364,833,792 | unmeasured | unmeasured | 0 |

The last run's high-water mark was 122,601,472 bytes at backend
initialization and 2,364,833,792 bytes at load. Their difference is a
change in peak RSS. It cannot isolate live tensor storage, compressed
pages, driver memory or a host headroom deficit. Each row is a single
admission. System pressure can change for reasons outside this process.
A flat swap counter does not clear a warning.

## Accounting for the mappings

At `b032e9cf84f2921887055f3bb09707e39839e515`, the verified Instruct GGUF
was 2,497,281,120 bytes (2,381.59 MiB). The logged CPU_Mapped and
MTL0_Mapped spans were 304.28 and 2,375.91 MiB. Adding them gives
2,680.19 MiB, larger than the entire file. They cannot both be disjoint
file payloads. The reported sizes do not establish a second resident copy.

The [pinned loader](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/src/llama-model-loader.cpp)
creates a mapping per input file. The [model implementation](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/src/llama-model.cpp)
wraps ranges of that backing for compatible devices. The [Metal path](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/ggml/src/ggml-metal/ggml-metal-device.m)
can wrap shared host pointers without copying. A no-copy view still has
lifetime and possible residency costs. The source path and log names
cannot quantify physical pages shared or pinned by this installation.

The [Qwen3 output fallback](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/src/models/qwen3.cpp)
requests the embedding tensor again if the optional output tensor is
absent. The log shows this request order and Q6_K token embeddings.
A row is `2560 / 256 × 210 = 2100` bytes. All 151,936 rows occupy
319,065,600 bytes (304.28 MiB). This is consistent with a tied head
sharing a file interval. A separate interval audit would have to establish
exact offsets and overlap. Do not budget 304 MiB of reclaimable memory.

| Component | Required work and limits |
| --- | --- |
| Input embeddings | One row per consumed token. The longest Instruct prompt has 201 tokens, at most 422,100 distinct Q6_K row bytes before alignment. This does not cap pages touched by mapping or prefetch. |
| Transformer | Every dense forward uses all 36 blocks. Streaming layers can change residency but still requires all corresponding coefficients and synchronization. |
| Output projection | The current backend computes all 151,936 logits (607,744 F32 bytes per row) before applying constraints. Unrestricted Thinking needs all eligible candidates. Restricting projection to legal successors would need independent validation and applies only to constrained final answers. |
| KV and graph workspace | Present only after context creation. A 1,024-position F16 KV estimate is 144 MiB. That figure was never observed on the last attempt. |
| Verification and metadata | The verifier streams 1 MiB hash chunks on the same descriptor. File cache, driver allocations and transient conversion costs cannot be recovered from these samples. |

Team 2's [E02 inventory](../engine/e02/results.md) covers **1.7B** with a
separate output tensor and a one-row embedding charge. Its engine can
retain file bytes and independent GPU buffers. Neither its ownership
strategy nor its byte totals establish the 4B loader's memory use.

## Decision and next evidence

1. Keep the existing pins, exact file verification, template checks and
   pressure and swap stops. The vocabulary-only path can validate token
   fit but cannot qualify model loading.
2. Before another physical proposal, reconcile file offsets by backing
   identity. Record the union of byte intervals, intersections, page-rounded
   spans, independent copies and release points separately. Existing peak
   RSS cannot fill in missing per-buffer residency. A later measurement
   would need separate admission and comparable host headroom.
3. A native loader with one immutable backing and checked views must retain
   that backing through command completion. The reviewed mmap path already
   supports this arrangement. Bounded layer staging is a larger engine
   change requiring numerical and lifetime tests. Avoid adding a full
   owned byte vector alongside full-device copies.
4. Verification cache control ends before native load. The pinned loader
   requests mmap prefetch and exposes no independent public switch for it.
   A no-prefetch build would require a separately reviewed backend pin and
   could defer pressure to first use. Disabling mmap, locking pages, direct
   I/O or changing placement has no demonstrated saving here. Retain the
   original model hashes and do not pool results across backend changes.

The current decision is to withhold matched generation. A future clean
load alone would still leave live context allocation, two-checkpoint
preflight, full token validation and separately granted generation open.
