# Study 002 · Loader and native engine feasibility

**Decision on 2027-01-01.** A Darwin read-ahead comparison is technically
isolatable in source. Hold execution. No new build, runtime switch, memory
limit, inference permission or matched-study amendment follows from this
assessment. The [ownership audit](loader.md) found no evidence of a
removable second full embedding copy. A directory dump would not establish
residency. An empty-context pass could justify further review but cannot
establish a durable memory saving.

## Smallest source difference

The reviewed llama.cpp source is
`7b923e60af99239b876f33c192b736623ab573cf`.
[Model setup](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/src/llama-model.cpp#L2032)
requests prefetch. The [loader](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/src/llama-model-loader.cpp#L1612-L1615)
passes the full extent for an mmap load. In the
[POSIX mapping path](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/src/llama-mmap.cpp#L705-L755)
Linux has a separate population flag. On Darwin the candidate difference
would omit only the initial WILLNEED advice over the non-lazy ranges.
Preserve the shared read-only mapping, offsets, lazy-range advice,
descriptor verification, device assignment and Metal no-copy views.
The public model options provide no independent control for this call.

Apple's [VM source](https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/vm/vm_map.c)
describes file read-ahead. Advice does not guarantee a particular page
state. The installed OS build may differ. Metal may still make the mapped
region resident, or computation may touch the same pages later. The
earlier descriptor cache change applied only while hashing and ended
before native mapping.

## Conditions for any later proposal

- Preserve both GGUF hashes, templates, model paths and the same verified
  open descriptor per load. Keep the original backend pin available.
  A patched backend needs its own identity and review.
- Use a rebuilt control and candidate from identical sources except the
  reviewed advice difference. Freeze compiler, SDK, architecture, flags,
  GGML, plugins, Metal resources, shim and instrumentation. Record source,
  patch and artifact digests. Require parity of the rebuilt control with
  the original before interpreting a comparison.
- Isolate builds in separate private prefixes. Resolve install names,
  dependency paths and hashes, then verify loaded image origins and
  digests in each fresh worker. A version string or server executable
  check cannot detect the wrong library loaded through an absolute
  install name. No system replacement, loader interposition or cache purge.
- Record the policy, eligible byte count, calls actually issued and
  return status without paths or addresses. If the control issues no
  effective advice request or placement, tensor ranges, mapped ownership
  or numerical behavior differ, the comparison cannot isolate read-ahead.
- Require a new reviewed protocol and explicit admissions. Preserve
  [all allocation barriers](allocation.md), exact native capacity and
  batch checks, visible telemetry, exclusive teardown, no retries and
  immediate stops on non-normal pressure or any swap-counter change.
  No first-use work follows an aborted setup. A stopped control is
  censored evidence, never a completed baseline.

## Distinguishing deferred work

Compare identical complete workloads only. Freeze the order and cold
versus warm definitions, record background headroom and prior file access,
and keep full-file verification identical. A new process alone does not
make the host file cache cold. Set a practical margin and repetition
policy from independent noise calibration before admitting measurements.
Do not select favorable starts or discard failed admissions.

| Observation needed | Interpretation |
| --- | --- |
| Matched baseline, hash, backend, model, live context and release samples | Locate the first failed interval. A load-only reduction supports a startup observation only. |
| Separately authorized synchronized first prompt, first full-vocabulary output and first decode | Compare new faults, page-ins, I/O, pressure and latency at first touch. A peak that catches up here is deferred demand. |
| Same forced token IDs, positions and full output checks through representative sequence and KV growth | Account for peak physical footprint over the entire lifetime, per-phase current footprint and total wall time. Report deferred I/O or latency even if footprint falls. |
| Teardown and host recovery | Distinguish a worker high-water mark from current residency. Track driver and mapped ranges separately, without adding potentially shared counters. |

A durable saving requires comparable, complete, numerically valid work
with a lower full-lifetime peak beyond the predeclared margin. If a gap
disappears, label it transient. If one arm stops, first-touch evidence is
missing, telemetry is inconsistent or the difference is within noise,
leave sustained savings unresolved. Never infer reclaimable bytes from a
pressure code or a sum of CPU and Metal views.

## Native 4B path agreed with the engine team

The current [geometry guard](../../crates/tetanus-cli/src/inspect/metal_zero.rs)
and [weight binding](../../crates/tetanus-cli/src/inspect/metal_zero/layers.rs)
target a 1.7B diagnostic. The [layout](../engine/forward/layer-layout.md)
has three positions. A valid 4B path needs the following work in order.

1. Verify both [pinned checkpoints](models.md) independently. Bind the
   actual tensor types, strides and ranges. Resolve a tied output from the
   descriptor and share the immutable backing through GPU completion.
   Avoid retaining a second complete copy. Check name and range aliases
   explicitly and reject unsupported packed formats.
2. Parameterize 36 layers, residual width 2,560, FFN width 9,728,
   32 query heads and eight KV heads at width 128. Query projection width
   is 4,096, independent of residual width. Cover the four-to-one grouping
   and RoPE base 5,000,000 in both scalar and Metal paths. Revalidate
   normalization gains, cache layout, retained taps and scratch lifetimes.
3. Establish fresh per-case sessions with bounded F16 KV, absolute
   positions, append and reset, chunked prefill and repeated one-token
   decode. Invalidate on failure. Verify cache lineage and output agreement
   across partitions against an independent 4B reference before timing.
4. Reuse the [native token inventory](inventory.md) for input-side
   checks. Compare forced-token traces and all 151,936 raw logits at
   requested positions. Preserve tie-breaking, thought EOG masking,
   natural and forced boundaries, exact final trie including EOG, separate
   budgets and independent ledger and scoring. A gathered set of final
   choices cannot validate unrestricted reasoning.
5. Require independent numerical and memory gates for each checkpoint
   before any study integration. Engine results must remain separate
   from the original backend. The invoice gate and sealed families
   remain unchanged.
