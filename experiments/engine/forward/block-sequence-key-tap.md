# Optional F32 rotated K in the synthetic block sequence

**Hypothesis.** Recording the current chunk's F32 rotated key before cache rounding leaves the output and stored cache bits unchanged, and the new trace agrees bitwise across the registered partition schedules.

Use the [same synthetic block and token labels](block-sequence.md), [0,42,42], with a fresh three-position cache for each run. Use the untraced [3] run as the transparency control. Compare it to traced [3], then compare traced [1,1,1], [1,2] and [2,1] to traced [3]. The optional `k_rope` binding is compact token/head/channel F32 storage for the current chunk. It has a four-byte aligned byte offset, covers exactly `tokens × 8 × 128 × 4` bytes, and is disjoint from all other bindings on the same backing allocation. The runner rejects a tap binding unless it has the explicit traced pipeline.

**Metrics and stop rule.** Require identical common named spans when tracing is enabled, and identical full-versus-split named spans with tracing enabled. Check read-only guards and finite initialized output. Require position-zero K to agree exactly with its normalized source and the two nonzero positions to yield distinct K. Check the cached F16 values against exact rounding of their same-source traced F32 K in token order. For all 3,072 F32 keys, report per-position maximum absolute difference and RMS against an independent F64 split-half rotation of the observed F32 pre-RoPE K. Use the Qwen3 frequency equation `angle(p,i) = p × 10^(-12i/128)`, with paired channels i and i+64 for i∈[0,64). This cross-backend result remains Unchecked. No numerical tolerance is selected in this test. Stop at the first violated structural check, command failure, nonfinite output, bitwise control mismatch or slot timeout. The portable tests plant invalid trace extent/alignment, cross-binding overlap, duplicate trace name and wrong cache position.

From the exact implementation worktree after a directly granted physical Mac slot:

```sh
MTL_DEBUG_LAYER=1 cargo test --locked -p tetanus-cli --test block_sequence \
  gpu::optional_rotated_key_matches_partitions_and_cache_rounding -- --ignored --exact --nocapture
```

Use the default locked Cargo test profile. Require one executed GPU test and record source SHA, hardware and runtime, exact comparison outcomes and the three F64 diagnostic rows. Keep raw output local. Synthetic inputs only. The test supplies no model accuracy or performance evidence.

## Physical trace screen · 2027-01-01

The exact filter above ran once at `c6016387452fd921792ede15676966a77e47ecbe` on the physical 8 GiB Apple M2 (Mac14,2, arm64), macOS 27.3.1 (26C91), with Homebrew Rust 1.101.0 and the default locked Cargo test profile. The log confirmed Metal API Validation, one pass and five filtered-out tests.

The untraced [3] and traced [3] runs matched bit-for-bit across the 30 shared named spans. Each traced split [1,1,1], [1,2] and [2,1] matched the traced [3] run across all 31 spans. The test verified finite outputs, preserved guards, position-zero key identity, distinct rotated key rows at the two nonzero positions and exact same-source conversion to all 3,072 F16 key-cache entries.

| Absolute position | F32 versus F64 coefficients | Maximum absolute difference | RMS difference | Verdict |
|---|---:|---:|---:|---|
| 0 | 1,024 | 0 | 0 | Unchecked |
| 1 | 1,024 | 2.166474928e−7 | 3.756641031e−8 | Unchecked |
| 2 | 1,024 | 2.714575376e−7 | 4.032943061e−8 | Unchecked |

The scalar comparison starts from the execution's observed F32 K normalization output. It characterizes rotation on this synthetic block, with no tolerance selected. Whole-block numerical parity against independent model data remains open.
