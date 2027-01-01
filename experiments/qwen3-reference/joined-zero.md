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

## Apple M2 calibration · 2027-01-01

The single release worker at `e87fb2f8a8d60e39d458fe9fdefc92ecb9128a2f`
completed on the 8 GiB M2 after the synthetic placement screen. Both
backends produced nine finite taps. **Numerical parity remains Unchecked.**
The [aggregate record](joined-zero-aggregates.json) includes the model pin,
build flags, macOS version, hashes and zero-based coordinates. System
swap-outs stayed at 3,583,368 pages of 16 KiB. Both memory snapshots
reported 59% free. These endpoints do not establish peak memory use.

| Tap | Unequal / total | Maximum absolute difference | RMS |
|---|---:|---:|---:|
| Q norm | 1986 / 2048 | 1.71661e-5 | 1.30821e-6 |
| K norm | 988 / 1024 | 9.15527e-5 | 5.90034e-6 |
| Q rotated | 1986 / 2048 | 1.71661e-5 | 1.30821e-6 |
| K rotated (identity alias) | 988 / 1024 | 9.15527e-5 | 5.90034e-6 |
| V | 1000 / 1024 | 6.55651e-7 | 1.02273e-7 |
| K cache | 0 / 1024 | 0 | 0 |
| V cache | 2 / 1024 | 6.10352e-5 | 1.92219e-6 |
| Attention | 4 / 2048 | 6.10352e-5 | 1.92219e-6 |
| Residual | 2043 / 2048 | 1.26064e-5 | 3.92508e-6 |

For each coordinate restore the stored F32 values and compute
`d = abs(cpu - metal)` in F64. Report `max(d)` and
`sqrt(sum(d*d) / count)`. Ignore the worst index when the maximum is zero.

Differences are present at the first observed Q and K normalization
coordinates and in V before rounding. The trace cannot isolate their
origin within the preceding projections. Both cache writes matched their
own source rounding rules. Two V coordinates rounded to different halves
across backends, starting at head 2, channel 114. Each KV head feeds two
query heads. An independent offline check reproduced each attention vector
by repeating each stored V head twice, accounting for all four attention
differences. No cache corruption was observed. This single position does
not establish an error tolerance for subsequent blocks or longer sequences.

Both pairs are adjacent binary16 values. For their midpoint m, the signed
offset in F32 units is `(v - m) / 2^(floor(log2(abs(m))) - 23)`. The table
uses decimal integers for the raw binary16 encodings. The negative pair
has decreasing encodings as the numerical value increases.

| V coordinate | CPU bits | Metal bits | CPU offset | Metal offset | Differing attention coordinates |
|---|---:|---:|---:|---:|---|
| (2, 114) | 44421 | 44420 | −1 | +20 | (4, 114), (5, 114) |
| (7, 123) | 8237 | 8238 | −16 | +80 | (14, 123), (15, 123) |
