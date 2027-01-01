# Synthetic three-token Qwen3 block sequence

**Hypothesis.** A tracked serial Metal encoder applying the existing primitives has identical named output bytes for a fresh three-token block and contiguous partitions of that block. This exercises layout, absolute positions and cache addressing with one synthetic layer.

The [fixture](../../../crates/tetanus-cli/tests/support/block_sequence.rs) uses the position-zero block's generated packed weights and gains. Use [0,42,42] as synthetic row labels with activation element i equal to ((i + label) mod 31 − 15) / 16. Both occurrences of 42 start with identical bytes. Use a fresh three-position arena for each partition schedule, with [3] as the control and [1,1,1], [1,2] and [2,1] as comparisons. No model, RNG, calibration split or development split is involved.

For each chunk, norm, serial packed projection and pointwise stages consume current token rows. Q and K norm use the same gains for every head row. RoPE uses the chunk's absolute positions and writes F16 K/V into only that chunk's slots in the full cache allocation. Attention receives the full visible prefix ending at the last token of the chunk and applies causal visibility starting from the chunk's first absolute position. The caller guarantees initialized prefix entries. No F32 nonzero pre-cache K tap is available on this path.

**Metric and stop rule.** Compare every named span byte-for-byte after successful completion for each split against the full chunk. Require finite written outputs and preserved input, gains, packed weights and arena guards. Portable controls must reject incomplete cache spans, overlap detectable only at full multi-token extent, invalid positions and 2-mod-4 cache offsets before dispatch. Stop at the first invalid binding accepted, command failure, readback failure, different span, or 60-second slot limit. Full-versus-split agreement is an operator composition control. It does not establish independent numerical accuracy.

From the exact implementation worktree after an exclusive physical Mac grant:

```sh
MTL_DEBUG_LAYER=1 cargo test --locked -p tetanus-cli --test block_sequence \
  gpu::partitioned_block_matches_full_prompt -- --ignored --exact --nocapture
```

Require one executed GPU test and report its exact SHA, macOS and GPU, Cargo test profile, and all tested partitions. Keep raw diagnostics local. This correctness screen collects no performance measurements.

## Physical partition screen · 2027-01-01

The exact filter above ran once at commit `4b6abd2a76b9d9a1ab66b86a8ecaf7d94c9f57d1` on the physical 8 GiB Apple M2 (Mac14,2, arm64), macOS 27.3.1 (26C91), and Homebrew Rust 1.101.0 under the default locked Cargo test profile. The log confirmed Metal API Validation, one pass and two filtered-out tests.

| Schedule for [0,42,42] | Chunks at absolute positions | Named spans bit-identical to [3] |
|---|---|---:|
| [3] | [0,3) | Control |
| [1,1,1] | [0,1), [1,2), [2,3) | 30 / 30 |
| [1,2] | [0,1), [1,3) | 30 / 30 |
| [2,1] | [0,2), [2,3) | 30 / 30 |

All four schedules produced finite output views, including both full F16 caches, and preserved read-only bytes and arena guards. Each full cache started poisoned with nonfinite F16 values. The test checked the completed arena, so it cannot reveal an early write that a later chunk overwrites. The span comparison also does not check against an independent whole-block numerical oracle. No F32 rotated K tap, real model, timing or throughput was part of this screen.
