# Instruct allocation barriers · 2027-01-01

The [single-output preflight](output-reserve.md) reached its first cell
boundary after file verification, model loading and empty-context release.
An earlier stop during this interval could avoid more work. Hypothesis:
the first abnormal host reading comes after loading the full model and
before allocating the empty context. An earlier or later change or a clean
exit does not support this prediction. This probe is diagnostic only.
It cannot authorize generation or complete either checkpoint preflight.

## Instruct-cache-v1 amendment · 2027-01-01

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
