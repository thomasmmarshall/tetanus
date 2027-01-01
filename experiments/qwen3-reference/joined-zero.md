# First Qwen3 block on CPU and Metal

Hypothesis: the same manifest-verified Qwen3-1.7B bytes permit one complete
block on each backend with nine finite, correctly shaped outputs. Compare
independent F32 CPU projections against the packed Metal path. Both start
fresh at token ID 0, absolute position zero, with no template or warmup.
Use calibration only. There is no random seed.

After coordinator release on a physical Apple Silicon Mac, run the release
worker once through [the supervisor](block_zero.py). Preserve the commit,
OS, device, executable hash, manifest identity, compiler options and memory
observations locally. Stop on a bad pin, binding or command failure, missing
or malformed output, nonfinite value, incorrect same-source cache rounding,
increased system swap-outs or less than 10% memory free at either boundary.
No retry or timing. Keep traces private.

Compare q_norm, q_rope and attention as 16 × 128, k_norm, k_rope, v,
k_cache and v_cache as 8 × 128 and residual as 1 × 2048. Widen half cache
values to F32. Require exact binary16 rounding from each backend's own V
including zero signs. Check K against rounded k_norm at zero, allowing either zero sign because the rotation may change it. Compare V independently across backends because a
consistent head permutation can survive the rounding check. Report maximum
absolute difference, RMS difference, worst coordinate and first differing
coordinate per tap. Signed zeros compare equal across backends.
Numerical agreement remains Unchecked. The two paths share model metadata,
so this cannot exclude a common mapping error.

At zero, rotation is identity and one visible value makes attention insensitive
to Q/K scores. A later separate control should compare [0,42,42] at positions
0–2 in fresh partitions [3], [1,2], [2,1] and [1,1,1], preserving every
position and resetting KV between partitions. This run excludes those cases.

## Dispatch

Use a clean, approved commit and a fresh directory under ignored runs.

```sh
TETANUS_MODELS_DIR="$model_directory" python3 -B experiments/qwen3-reference/block_zero.py \
  --released --output-dir runs/block-zero-01
```

The synthetic arena versus separate-buffer screen must pass first. Keep
the resident bytes and all Metal buffers alive through command completion.
Investigate structural failures before another admission. For discrepancies,
report the earliest differing boundary in graph order and retain all nine
aggregates. A later all-layer control will compare residuals 0, 13 and 27,
final RMS and all 151936 raw logits against the archived calibration oracle.
