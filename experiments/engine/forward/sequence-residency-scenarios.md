# E10 sequence retention scenarios

## Protocol

If earlier schedules retain their immutable Metal buffers and shared arena
after their local owners release them, their payload would add linearly to the
current schedule. Model zero through three earlier bundles using the
[sequence ledger](all-layer-sequence-bytes.md). Each bundle includes its
immutable payload and arena once. The checkpoint, prefix guard and final
result are current-schedule charges. Use the largest registered prefix while
encoding and a final-readback control that conservatively retains current
immutable payload. Compare the four rows with hand-calculated totals and
stop at the first discrepancy. No model, device, logs, or timing is involved.
The test uses fixed shapes in the locked default Cargo test profile.

## Results and limits

A hypothetical retained bundle adds 1,104,423,184 bytes. It comprises
1,101,459,712 immutable bytes across 311 Metal buffers and a 2,963,472-byte
arena. Per schedule the immutable buffers contain eleven bindings for each
of 28 layers, one compact embedding buffer, one final gain and one output
projection. The checkpoint contributes 1,282,439,264 bytes once. The largest
prefix is 1,584,128 bytes and the final output is 1,921,536 bytes. These two
phases are separate.

| Earlier bundles retained | Earlier bundle bytes | Current encode and maximum prefix | Conservative current readback |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 2388446576 | 2388783984 |
| 1 | 1104423184 | 3492869760 | 3493207168 |
| 2 | 2208846368 | 4597292944 | 4597630352 |
| 3 | 3313269552 | 5701716128 | 5702053536 |

The encode column uses the largest prefix across the registered schedules
as an envelope. The final schedule itself is a two-chunk partition with a
two-position prefix. Readback allows the current immutable buffers to outlive
their local handles. The zero-earlier-bundle row reproduces the previous ledger.
The four rows are conditional payload sums, neither measured physical residency
nor bounds on actual footprint. They exclude allocation rounding, command and
pipeline objects, driver allocations, and host or OS memory activity. System
swap counters alone cannot establish whether any earlier bundle remained
resident or attribute the swap to any schedule or component.

After archive loading, the parent retains only the three positions for the
five `WIDTHS` entries, or 480,384 Python values, plus metadata and container
overhead. Archive parsing can temporarily hold more. A Python value count does
not establish the process footprint. The worker's completed command sequence
does not guarantee supervisor acceptance. The pinned supervisor rejects
increased postflight swap before invoking comparison or writing a
`comparison.json` result.

Run `cargo test --locked -p tetanus-cli --test layer_high_water` for the
independent scenario comparison. All three ledger tests passed.
