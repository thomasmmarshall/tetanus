# E08 · Scratch placement for one session

**Status** — Six synthetic placement tests passed in the debug test profile on the Apple M2 with macOS 27.3.1 and Homebrew Rust 1.101.0. This checks the source in this change against deterministic schedules 0–31. The release planning report below covers the synthetic graph only. See the [task register](../tasks.md) and [engine prior work](../../../docs/prior-art.md#model-specific-metal-inference--2027-01-01).

## Decision

Can reusing aligned ranges after completion reduce required scratch in a repeated layer schedule without any live overlap? The control reserves a dedicated range for each temporary in the same order. The treatment takes the first aligned gap among live ranges. Each arm retains the same weights, token capacity and conversion reserve. The only planned claim concerns allocation offsets for this synthetic schedule.

## Contract

The [planner](../../../crates/tetanus-arena/src/lib.rs) sorts by first write, then original input index. A value is live from first write through the later of last use and final GPU access, endpoints included. At the start of step t the executor must guarantee that **all** earlier step completions have retired. An encoding or submission counter does not supply that guarantee. For independent queues the caller must establish a common completion order or keep buffers separate. The allocator cannot discover missing dependencies.

The base address must satisfy the largest requested alignment. All alignments are powers of two. Let H be the largest byte end, exclusive. Scratch reservation S is H rounded up to base alignment, or zero for no values. Planned bytes are

    weights + (bytes per token × token capacity) + fixed overhead + conversion copies + S

Charge keys and values across all layers in the per-token term. Include allocator and command overhead in the caller allowance. Charge overlapping growth copies as extra conversion bytes. The limit is usable memory after headroom. Overflow or a limit breach rejects the plan before allocating backing storage. Host metadata and allocator fragmentation require separate headroom. A failed greedy placement does not exclude a more compact schedule.

Require each first write to initialise its entire range. A cancelled executor must drain its submitted work before handing off scratch, even when the logical request has ended. The static plan cannot perform a wait or wipe secrets. E09 must supply those guarantees and measure actual working memory before real use.

## Schedule and stop rules

1. After execution approval run `cargo test --locked -p tetanus-arena --test placement`. The [tests](../../../crates/tetanus-arena/tests/placement.rs) use fixed boundary cases and deterministic schedules 0–31, each with 48 values. Replay two sessions with distinct byte markers. Poison storage on release, check every write and subsequent read and compare touched ends after rounding against S. Include a cancelled prefix with outstanding work. Stop on any collision, stale read, non-determinism, accounting mismatch or acceptance of an invalid request.
2. Run `scripts/check`. Reserve a quiet physical M2 window separately for `cargo test --release --locked -p tetanus-arena --test report -- --ignored --nocapture`. This host-only planner test has its own schedule in place of the inference replay in the [shared protocol](../protocol.md). No calibration or sealed examples enter the test.
3. The [report](../../../crates/tetanus-arena/tests/report.rs) uses 28 synthetic layers of eight temporaries each, 4–32 KiB per value, 256-byte alignment, one extra step of logical use and three steps of outstanding device work. There is no randomness. Run one warmup pair and 20 measured pairs with alternating order. Each elapsed interval covers 1,000 plan constructions and drops. Scratch allocation and range touches occur outside those intervals.
4. Stop at the scheduled count or first failure. Compare the highest touched exclusive offset with S, which should agree exactly on these aligned shapes. Report S for each arm, fractional saving `1 − S_reuse / S_dedicated`, total planned bytes and median planning ns per call. Keep dedicated allocation as the control. If reuse saves no scratch, park it for this graph. Planning time is descriptive. Touched extents are simulated offset checks, never process footprint or physical DRAM traffic.

Record raw aggregate rows, including failures, alongside this protocol after execution. Include tested commit, CPU, OS, compiler, release flags and scheduling conditions. Keep raw diagnostics local. No chart is planned. Revisit with E06 shapes and E09 fences before making runtime claims.

## Host results · 2027-01-01

On a physical Apple M2 running macOS 27.3.1, commit `2d5f61efa186a56f16c4591a46e6235d57820966` passed the placement checks and the release report above. Rust 1.101.0 used Cargo's default release flags for the report. The host timing ran separately from other project jobs. The [40 measured intervals](report.csv) exclude the warmup pair.

| Mode | Scratch bytes | Highest touched end (exclusive) | Total planned bytes | Median ns per plan |
| --- | ---: | ---: | ---: | ---: |
| Dedicated | 4,128,768 | 4,128,768 | 214,892,544 | 995.27 |
| Reuse | 143,360 | 143,360 | 210,907,136 | 4,543.48 |

Every interval agreed with the predicted scratch extent. Reuse saved 3,985,408 bytes (96.53% of scratch). It cost more planning time. The median per arm uses the middle two of 20 sorted elapsed times, averaged and divided by 1,000 plans. The first reuse interval took 7.44 ms and the last took 4.26 ms, so the median describes this run only. Keep reuse for testing on E06 shapes with E09 completion fences and retain dedicated offsets as the control. Process footprint and device traffic remain unmeasured.
