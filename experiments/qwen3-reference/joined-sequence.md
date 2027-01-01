# Pinned block zero across chunk boundaries

Hypothesis. Each backend preserves its own nine output tensors bit for bit
when a cold three-token pass is partitioned. Use the calibration IDs
[0,42,42] at positions 0–2 without padding, template or BOS. Use one
manifest-verified Qwen3-1.7B Q4_K_M image for one diagnostic worker. No RNG,
warmup, development rows, timing or generation.

Run [3] then [1,1,1], [1,2] and [2,1]. Each schedule starts with independent
empty caches. Keep prior K/V only inside a schedule. Use capacity three,
absolute RoPE positions, contiguous F32 activation rows and full F16 caches.
The repeated IDs exercise two distinct positions and prefix lengths.
Require the pinned geometry, epsilon 1e-6 and RoPE base 1000000. Preserve
tracked resources through completion. Do not resume partial caches.

For every position retain the [nine first-block taps](joined-zero.md),
including actual rotated K before storage. Reject missing, malformed or
nonfinite rows. Verify each cache against its own F32 source rounded to
binary16. Compare each split to the full pass on that same backend including
zero signs. For the full pass report the first differing coordinate, worst
coordinate, maximum absolute difference and RMS across CPU and Metal per
tap and position. Cross-backend numerical parity stays Unchecked. These
controls cannot detect all shared mapping errors or establish model quality.

After synthetic validation and coordinator dispatch on a physical Apple
Silicon Mac, use a clean checkout and fresh ignored output directory.

```sh
TETANUS_MODELS_DIR="$model_directory" python3 -B experiments/qwen3-reference/block_sequence.py \
  --released --output-dir runs/block-sequence-01
```

Record the device, build, worker provenance and system memory snapshots.
Stop on a pin, dispatch or validation failure, missing telemetry, any
swap-out increase or less than 10% memory free at either worker boundary.
The worker bracket covers the entire comparison. It cannot attribute memory
changes to individual partitions. Keep raw traces local. No automatic retry.
