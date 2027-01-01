# Instruct allocation barriers · 2027-01-01

The [single-output preflight](output-reserve.md) reached its first cell
boundary after file verification, model loading and empty-context release.
An earlier stop during this interval could avoid more work. Hypothesis:
the first abnormal host reading comes after loading the full model and
before allocating the empty context. An earlier or later change or a clean
exit does not support this prediction. This probe is diagnostic only.
It cannot authorize generation or complete either checkpoint preflight.

## Instruct-context1024-v1 · 2027-01-01

At `c86e6dbd7edc6de04d027d6699bd2b3fef04d525` the native
[development inventory](inventory.md) counted all 324 untruncated prompts
including template tokens. Maximum required lengths for Instruct,
Thinking-128 and Thinking-512 were 217, 348 and 732. The largest includes
203 prompt tokens, 512 sampled thought tokens, one closure and 16 final
tokens. This leaves 292 positions at 1,024. No case selection or clipping.
The matched study remains registered at 2,048 positions.

Hypothesis for one empty Instruct context: halving the context to 1,024
reduces the F16 KV reservation from 288 to 144 MiB and permits normal
pressure with zero swap-out growth through teardown. Predicted bytes are
`1024 × 36 layers × 8 KV heads × 128 components × 2 (K,V) × 2 bytes`.
Check exact total and per-sequence capacities in the native shim and
independently verify the Python capacity readback. A missing allocation
leaves KV size unmeasured. Any guard stop fails readiness.

Hold the preceding 512 logical batch, 64 physical microbatch, one output,
descriptor cache policy, Instruct model, seed, M2 host and all eight
barriers fixed. Compare peak RSS at each edge, effective native settings,
KV and compute reservations, first abnormal sample and overall swap delta.
These samples cannot establish causation. An empty context cannot verify
generation stability or numerical parity. This changes only the allocation
diagnostic. No matched data are pooled across runtime configurations.

Require a fresh grant and clean checkout at the exact merged revision.
Execute once, with no retries or decode. Retain the 180-second deadline,
five-minute reservation including setup, and exclusive cleanup through
worker exit. No approval can be issued. Stop on any non-normal pressure,
swap counter change, invalid telemetry, failed identity or settings check,
invalid barrier or timeout.

```sh
python3 -B experiments/002/diagnose.py --protocol instruct-context1024-v1 --models "$MODELS" --released-commit "$SHA" --mac-slot-granted
```

The scripted worker checks that only the diagnostic requests 1,024 and
the original 2,048 settings are unchanged after teardown. All eight barrier
faults remain covered.

## Historical Instruct-ub64-v1 · 2027-01-01

The cache diagnostic first saw warning pressure and 2,968 additional
16 KiB swap-out pages while the empty context was live. The hypothesis
for a separate diagnostic is that reducing physical microbatch capacity
from 512 to 64 lowers the MTL0 compute reservation below 172.01 MiB and
allows normal pressure with zero swap-out growth through teardown.
An earlier stop leaves the reservation contrast unmeasured. Any guard
stop fails readiness, even if the compute reservation falls.

Use exactly the eight cache-diagnostic barriers and all its controls below,
changing only physical microbatch capacity. Keep the logical batch at 512,
one output per sequence and globally, 2,048 positions, F16 KV, four threads,
the same Instruct pin and the same descriptor-scoped verification cache
option. Expect 288 MiB of KV. Require exact native readback of logical and
physical limits. Record peak RSS by edge, first abnormal sample, overall
swap delta, native placement and buffer reservations when reached. No
attribution from individual samples. No throughput or accuracy comparisons.

Only on a separate direct grant in a fresh private checkout at the approved
merged revision, run once. Reserve five minutes including setup. The
180-second deadline covers normal teardown. Keep exclusivity through
emergency cleanup and final sampling. No retries, decode or token plans.

```sh
python3 -B experiments/002/diagnose.py --protocol instruct-ub64-v1 --models "$MODELS" --released-commit "$SHA" --mac-slot-granted
```

The matched dispatcher still requires 512/512. A successful empty context
would require further review before considering a new matched protocol.
Different microbatches can change numerical behavior. The shim uses a new
entry-point name so stale bindings fail before model access.

Offline checks passed for six diagnostic tests, ten adapter tests and
nineteen dispatcher tests. The synthetic native call checks both 512/64
and the unchanged 512/512 default. Matched runtime validation rejects
512/64. The trusted local compiler built the revised shim and bound it
against llama.cpp 1.2.0 without opening weights.

## Historical Instruct-cache-v1 amendment · 2027-01-01

The previous protocol first observed warning pressure after native load
and before context creation. This separate diagnostic tests whether avoiding
file-cache warming during full verification permits normal pressure at load.
Compare the first bad edge, absolute swap counters and child peak RSS with
the original result. A warning or any counter increase by the loaded edge
does not support the hypothesis. A clean load alone cannot establish
causation or generation readiness.

Use the original controls and stops below with two changes. Request
Darwin `F_NOCACHE` only on the newly opened verification descriptor during
the entire SHA-256 read. Restore ordinary caching on that same descriptor
before verification completes and before the native backend sees it.
Fail on either toggle error. Neither host policy nor mmap prefetch changes.
A successful toggle cannot establish that no pages were cached.

Also sample an eighth edge named `backend` between `verified` and `loaded`.
This separates shim binding and backend initialization from the native
model-open call, which includes device lookup, mmap and model checks.
The added synchronization changes timing. Use this exact command at the
separately granted new revision, once only.

```sh
python3 -B experiments/002/diagnose.py --protocol instruct-cache-v1 --models "$MODELS" --released-commit "$SHA" --mac-slot-granted
```

The 180-second deadline includes normal teardown and final telemetry for
success. Emergency cleanup can overrun it. Keep the five-minute slot
exclusive until the process exits. No approval or generation path is
available. A clean diagnostic would justify proposing a separate matched
preflight under review. Stop and retain the observed prefix on failure.

Five synthetic diagnostic tests cover all eight edges, the cache request,
and failure before model open with backend cleanup. File-level toggle and
failure handling are checked separately in the checkpoint suite.

## Historical instruct-allocation-v1 protocol at edc7733

Require one new direct grant for the exact merged SHA in a fresh private
checkout on the same 8 GiB M2. Keep builds, hooks and other model activity
quiet. Use the same absolute trusted model directory, verified Instruct
descriptor, single-output shim, development hashes, Apple Silicon toolchain,
2,048 positions, F16 KV, 512 batch and microbatch, four threads and Metal.
Use the registered base seed for a single empty context. No decode, token
preparation, Thinking load or sealed inputs. A five-minute slot includes
setup. The supervised window is 180 seconds including teardown.

```sh
python3 -B experiments/002/diagnose.py --protocol instruct-allocation-v1 --models "$MODELS" --released-commit "$SHA" --mac-slot-granted
```

The child waits for the parent to validate each ordered message, read
system swap pages and pressure, and acknowledge the step. Capture child
peak RSS in bytes at each edge on macOS. This high-water mark can stay
flat after releases. Elapsed times include earlier barriers.

| Edge | Completed work |
| --- | --- |
| spawn | Fresh interpreter, before opening the checkpoint |
| verified | Full descriptor size, SHA-256 and stability checks |
| loaded | Backend, model and embedded template checks |
| allocated | One live empty context with checked settings |
| freed | Context released, model still open |
| unloaded | Model and backend released, descriptor still open |
| closed | Verified descriptor closed |

Sample before spawning and after joining even on handled worker failure.
Stop before acknowledging any non-normal pressure, changed swap count,
missing telemetry, invalid message or expired deadline. Abort on startup,
artifact, runtime or exit failure. Kill and join a still-live worker on
abort. No replacements or retries. A forced exit cannot establish graceful
teardown. Keep raw diagnostics under the private ignored runs directory.
Record the first failed edge, reached prefix, host page size and after
minus before pages for the whole window. Do not sum nested deltas.

Use the first affected interval to prioritize follow-up. Check file cache
behavior if verification is implicated, mapped buffers and background
footprint at load, and KV and workspace at allocation. A release-only change
requires separate investigation of delayed host accounting. System counters
cannot identify the allocating process. A clean sample cannot rule out
transient pressure. No automatic retry or change to matched controls follows.

## Synthetic checks

Run `python3 -B experiments/002/test_diagnose.py`. Four tests passed with
scripted resources, covering ordered entry and teardown, a mismatched
acknowledgement, malformed and missing messages, and fail-closed pressure,
swap and sample errors at all seven edges. No model was opened.

## 2027-01-01 physical result · stopped at the loaded barrier

One separately admitted diagnostic ran at
`edc773322907f3d058c53d91576fbcf8d8cdeadf` with
`--protocol instruct-allocation-v1` on Mac14,2, Apple M2, 8 GiB RAM,
macOS 27.3.1 (26C91). The registration SHA-256 was
`6803b4e1ca74607c94211beb37ae53b5a657265c6d2ea1b1b702568436826b90`.
The shim SHA-256 was
`2eaade64777b3820d149c0f3f8a0d0e9ebf2b974097e0a0a421bb4244c6f24a5`.
The shim used Apple clang 21.0.0 (clang-2100.3.34.2), llama.cpp 1.2.0
and GGML 1.4.0 with `-std=c11 -O2 -Wall -Wextra -Werror -dynamiclib`.
The verified Instruct Q4_K_M artifact is pinned in
[candidates.lock](candidates.lock). The native load reported 37/37 layers
offloaded.

| Sample | Pressure level | Child peak RSS (bytes) | Elapsed (ns) |
| --- | ---: | ---: | ---: |
| Before spawn | 1 | | |
| Spawn | 1 | 27,164,672 | 69,447,167 |
| Verified | 1 | 29,327,360 | 1,559,749,083 |
| Loaded | 2 | 1,836,400,640 | 6,586,338,333 |
| After join | 2 | | |

All five samples recorded 3,583,368 cumulative swap-out pages at
16,384 bytes per page. The whole supervised window lasted 6,624,544,334 ns
and its swap-out delta was zero. The first abnormal pressure sample was
at the loaded barrier, after a normal sample at verification. The parent
withheld the loaded acknowledgement, killed and joined the worker, and
recorded exit code -9. The worker reached no context allocation, token
preparation or decode. No approval or outcomes were produced.

The observed interval supports the boundary prediction. The sampled host
counters and child RSS high-water mark do not attribute pressure to a
particular process or allocation, and forced exit does not establish
graceful teardown. The result does not qualify the preflight or authorize
generation. Raw events and native diagnostics remain local.

## 2027-01-01 physical result · instruct-cache-v1 stopped at allocation

The separately admitted diagnostic ran once at
`45d2c3b0588d04e218f592832e9c01eaf39d4a31` on Mac14,2, Apple M2,
8 GiB RAM, macOS 27.3.1 (26C91), using the amendment command above.
The registration SHA-256 was
`6803b4e1ca74607c94211beb37ae53b5a657265c6d2ea1b1b702568436826b90`.
The shim SHA-256 was
`fd29e4182f16e63bea9e0a1a25c9eb081cd4f24e15198166ce539f22e560cefd`.
The shim used Apple clang 21.0.0 (clang-2100.3.34.2), llama.cpp 1.2.0
and GGML 1.4.0 with `-std=c11 -O2 -Wall -Wextra -Werror -dynamiclib`.

The `verified` barrier follows the Instruct artifact check and both
verification-descriptor cache toggles. The `backend` and `loaded`
barriers then completed in order. The `allocated` barrier follows runtime
validation for the single empty context. The native log recorded 37/37
layers offloaded, 2,048 context positions, 512 batch and microbatch,
F16 K and V, flash attention disabled, one global and per-sequence output
and one output in each graph reservation. MTL0 KV and compute reservations
were 288.00 MiB and 172.01 MiB. The registered settings used four threads
and seed 20270101.

| Sample | Pressure level | Cumulative swap-out pages | Child peak RSS (bytes) | Elapsed (ns) |
| --- | ---: | ---: | ---: | ---: |
| Before spawn | 1 | 3,583,368 | | |
| Spawn | 1 | 3,583,368 | 27,148,288 | 69,861,375 |
| Verified | 1 | 3,583,368 | 29,310,976 | 3,147,939,083 |
| Backend | 1 | 3,583,368 | 123,748,352 | 3,567,983,208 |
| Loaded | 1 | 3,583,368 | 2,417,049,600 | 6,584,222,208 |
| Allocated | 2 | 3,586,336 | 2,417,049,600 | 6,768,000,083 |
| After join | 2 | 3,586,336 | | |

The first abnormal sample was at `allocated`. The parent withheld the
acknowledgement, killed and joined the worker, and recorded exit code -9.
The whole supervised window lasted 6,812,841,834 ns with a swap-out delta
of +2,968 pages at 16,384 bytes per page (46.375 MiB). The closing sample
observed the same increase. No `freed`, `unloaded`, or `closed` barrier was
recorded. There was no token preparation, decode, Thinking load, approval
or outcome.

The original attempt first sampled warning pressure at `loaded` with
zero swap-out delta. This attempt passed the load-boundary prediction
and still failed the overall guard. The new barrier, cache option and
separate admissions limit the comparison to observed edges and counters.
These observations do not assign causation or establish a timing gain,
graceful teardown or generation readiness. Raw records remain local.

## 2027-01-01 physical result · instruct-ub64-v1 stopped at allocation

The separately admitted diagnostic ran once at
`69f7606e77887a36a18a6870ebd8d80b91608ea7` using the ub64 command
above on Mac14,2, Apple M2, 8 GiB RAM, macOS 27.3.1 (26C91).
The registration SHA-256 was
`6803b4e1ca74607c94211beb37ae53b5a657265c6d2ea1b1b702568436826b90`
and the shim SHA-256 was
`bc26da5610aa735d2bc2bf13e7c479da5e1be059d06a8669544370bd78f5c5e6`.
The shim used Apple clang 21.0.0 (clang-2100.3.34.2), llama.cpp 1.2.0
and GGML 1.4.0 with `-std=c11 -O2 -Wall -Wextra -Werror -dynamiclib`.

The verified, backend and loaded barriers completed in order with the
same descriptor-scoped verification cache control. The allocated barrier
followed successful runtime validation. The native log recorded 37/37 layers
offloaded, 2,048 context positions, logical batch 512, physical microbatch
64, F16 K and V, flash attention disabled and one output globally and per
sequence. The registered empty-context settings used four threads and seed
20270101. MTL0 KV was 288.00 MiB. The logged MTL0 compute reservation was
21.50 MiB, down from 172.01 MiB in the 512-microbatch cache diagnostic.

| Sample | Pressure level | Child peak RSS (bytes) | Elapsed (ns) |
| --- | ---: | ---: | ---: |
| Before spawn | 1 | | |
| Spawn | 1 | 27,099,136 | 73,854,292 |
| Verified | 1 | 29,261,824 | 3,158,835,542 |
| Backend | 1 | 124,289,024 | 3,535,609,125 |
| Loaded | 1 | 2,382,807,040 | 5,956,349,917 |
| Allocated | 2 | 2,557,034,496 | 6,084,583,750 |
| After join | 2 | | |

All seven samples recorded 3,586,336 cumulative swap-out pages at
16,384 bytes per page. The whole supervised window lasted 6,132,128,042 ns
with zero swap-out growth. The parent withheld the allocation
acknowledgement at the first abnormal sample, killed and joined the worker,
and recorded exit code -9. No freed, unloaded or closed barrier was recorded.
There was no token preparation, decode, Thinking load or approval.

The smaller reservation met the buffer hypothesis. The pressure stop failed
readiness. The runs establish observed buffer sizes and guard outcomes
under their respective admissions. They do not attribute pressure or swap
differences, establish a timing improvement or verify graceful teardown or
generation. Raw records remain local.

## 2027-01-01 physical result · instruct-context1024-v1 stopped at load

The separately admitted diagnostic ran once at
`b032e9cf84f2921887055f3bb09707e39839e515` using the context1024 command
above on Mac14,2, Apple M2, 8 GiB RAM, macOS 27.3.1 (26C91).
The registration SHA-256 was
`6803b4e1ca74607c94211beb37ae53b5a657265c6d2ea1b1b702568436826b90`
and the shim SHA-256 was
`1844b4286f9fb074f02b188d7abe54066501ed43d6a98f2a9654a9bb1a5bf43d`.
The shim used Apple clang 21.0.0 (clang-2100.3.34.2), llama.cpp 1.2.0
and GGML 1.4.0 with `-std=c11 -O2 -Wall -Wextra -Werror -dynamiclib`.

The descriptor verification and backend barriers completed in order.
The native load log recorded 37/37 layers offloaded for the pinned
Instruct checkpoint. The planned empty context retained the 512 logical
batch, 64 microbatch, one output and seed 20270101. The stop occurred
before the worker could allocate that context or validate its settings.

| Sample | Pressure level | Child peak RSS (bytes) | Elapsed (ns) |
| --- | ---: | ---: | ---: |
| Before spawn | 1 | | |
| Spawn | 1 | 27,148,288 | 69,725,791 |
| Verified | 1 | 29,310,976 | 3,166,416,041 |
| Backend | 1 | 122,601,472 | 3,624,262,625 |
| Loaded | 2 | 2,364,833,792 | 6,998,076,291 |
| After join | 2 | | |

All six samples recorded 3,586,336 cumulative swap-out pages at
16,384 bytes per page. The supervised window lasted 7,063,984,667 ns
with zero swap-out growth. The parent withheld the loaded acknowledgement
at the first abnormal sample, killed and joined the worker, and recorded
exit code -9. There was no empty context, token preparation, decode,
Thinking load or approval.

The guard stop failed readiness. The 1,024-position KV and compute
reservations remain unmeasured. The first abnormal sample occurred before
any context allocation, so this run cannot attribute the pressure change
to context size or establish a timing gain or graceful teardown. Raw
records remain local.
