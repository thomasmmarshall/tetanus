# 000 · M2 hardware baseline

Design only, 2027-01-01. No timed runs. [Systems precedents](../../docs/systems.md)

**Hypothesis.** A batch-one dense weight scan larger than cache will be limited primarily by memory traffic. A small dispatch may instead spend most of its time submitting and synchronizing work.

**Controls.** Generate synthetic F32 inputs from seed 0001. Compare an independent scalar Rust reference with a Metal matrix-vector kernel and a streaming read with a checksum over the same logical bytes. Time an empty dispatch separately. Fix queue depth at one. Preallocate shared buffers, validate all outputs against F64 accumulation before timing and separate shader compilation from steady state.

**Plan.** Use 4096 columns and 1024, 4096 and 16384 rows. Run five warmups and 30 measured repetitions per shape, alternating implementation order. Record elapsed host time through completion, GPU duration where available, median and p95, and logical matrix bytes per second (4 × rows × columns / seconds). Report this separately from physical DRAM traffic. For the two largest shapes, compare median matrix throughput to the scan. Below 70% in either case, investigate scheduling and reduction overhead before calling the kernel bandwidth limited. Above that threshold is supporting evidence only.

**Stop.** Reject nonfinite results or errors above 1e-5 + 1e-4 × sum of absolute products per row. Stop on swap growth, memory pressure warnings, thermal throttling or allocation failure. Preserve failures. Record OS, chip, memory, power state, compiler, flags, commit, seed and aggregate CSV alongside plot source. No model or sealed data. Separate future SSD experiments must distinguish cache hits from device reads.
