# 000 · M2 hardware baseline

Frozen before timing on 2027-01-01. [Systems precedents](../../docs/systems.md)

**Hypothesis.** A batch-one dense weight scan larger than cache will be limited primarily by memory traffic. A small dispatch may instead spend most of its time submitting and synchronizing work.

**Controls.** Generate synthetic F32 inputs from seed 0001. Compare an independent scalar Rust reference with a Metal matrix-vector kernel and a streaming read with a checksum over the same logical bytes. Time an empty dispatch separately. Fix queue depth at one. Preallocate shared buffers, validate all outputs against F64 accumulation before timing and separate shader compilation from steady state.

**Plan.** Use 4096 columns and 1024, 4096 and 16384 rows. Run five warmups and 30 measured repetitions per shape, alternating implementation order. Record elapsed host time through completion, GPU duration where available, median and p95, and logical matrix bytes per second (4 × rows × columns / seconds). Report this separately from physical DRAM traffic. For the two largest shapes, compare median matrix throughput to the scan. Below 70% in either case, investigate scheduling and reduction overhead before calling the kernel bandwidth limited. Above that threshold is supporting evidence only.

**Stop.** Reject nonfinite results or errors above 1e-5 + 1e-4 × sum of absolute products per row. Stop on swap growth, memory pressure warnings, thermal throttling or allocation failure. Preserve failures. Record OS, chip, memory, power state, compiler, flags, commit, seed and aggregate CSV alongside plot source. No model or sealed data. Separate future SSD experiments must distinguish cache hits from device reads.

The streaming control reads the same F32 matrix once and sums the raw 32-bit words modulo 2³², one partial checksum per row. Compare every partial with a Rust checksum. Time the scalar Rust matvec as a separate host control. Include one no-op Metal compute dispatch per repetition and keep command buffer creation, encoding, commit and completion inside each Metal host timer. The 70% comparison uses GPU times when both metrics are available and host times otherwise. Define p95 by the nearest rank and take the arithmetic mean of the middle two values for even-sample medians. A rise in the system's cumulative swap-out pages is a conservative stop signal. Check Foundation thermal state, system swap-outs and the memory pressure query between repetitions. Stop at serious or critical thermal state, on a pressure warning when exposed by the OS or when the free percentage reported by the memory pressure query falls below 10%. Record the room/power conditions separately if available.

## Bounded filesystem control

**Hypothesis.** Repeated buffered sequential reads may outrun sequential reads issued with Darwin's per-descriptor `F_NOCACHE` hint.

**Controls.** Stage and sync one 256 MiB synthetic file made from seed 0001 in the current temporary directory. Record the filesystem and device separately. Use queue depth one and a single reusable 1 MiB buffer in both conditions. The conditions are buffered warm reads and reads with `F_NOCACHE` enabled. Open separate descriptors for the cache policies and rewind outside timing. Compare the complete file byte-for-byte with regenerated data during setup and after timing, separately from sample timing. Staging is excluded from read timings and the temporary file is removed at scope exit.

**Metric and stop.** Run five warmups and 30 measured full-length reads per condition, alternating order. Report host median, nearest-rank p95 and requested bytes per median second. Cache behavior can differ across filesystem, OS and device layers. Treat `F_NOCACHE` as a cache hint and report physical device bytes as unobserved. Stop on the same system signals as the Metal baseline, any incomplete file read or any byte mismatch. The benchmark uses no model or sealed evaluation inputs.
