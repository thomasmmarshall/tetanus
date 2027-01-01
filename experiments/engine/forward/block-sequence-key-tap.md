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
