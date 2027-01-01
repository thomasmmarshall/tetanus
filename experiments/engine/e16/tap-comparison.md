# E16 · Synthetic activation readback versus reduction

**Hypothesis.** Consuming borrowed post-SwiGLU rows in a reusable three-row tile will preserve the full-capture channel scores. Its final vector should use fewer bytes than seven valid rows, but can cost more than a single row. This CPU callback test makes no timing or device traffic claim.

Run two separate forwards with the same inputs and one layer at a time. Layer IDs 0 and 1 use widths 4 and 257. Set each gate row to (1, 0), up row c to (0, (−1)^c × (1 + c mod 5)) and down to the first coordinate. Each row is (1, x). Use x prompts [−1], [2, −4], [4, −8, 2, −6], each padded to four rows with NaNs. Also run the first prompt alone. No masks, cache, random draws or model data. All examples are synthetic development controls.

Check callback layer, prompt and row order and projected output. One arm retains every valid F32 product row in order, then runs a separate channel-first oracle. The other copies valid rows into one reusable F32 tile, pushes each full tile and flushes the remainder. Use exclusive cumulative valid-row ends in both arms. Require exact agreement between the resulting F64 scores for every channel. As an independent check compare each with SiLU(1) × (1 + c mod 5) × m, where m is 1 for the single prompt or (1 + 3 + 5)/3 = 3 for the three equally weighted prompts. Require finite scores with absolute error ≤ 2e−6 against the analytic value. Stop on any discrepancy. Report maximum between-arm error, payload lengths and temporary array bytes. Keep the two arms' result vectors used by the test comparator outside each other's storage totals.

## E10 block zero

Use the named post_swiglu view from [the synthetic layout](../../../crates/tetanus-cli/tests/support/synthetic_block.rs) at layer and position zero. Preregister one F32 row of width 6144. Round the existing analytical reference to F32 once and borrow the row directly as a one-row tile. Require the single-row full reduction and the tiled output to equal the widened absolute values exactly, including the last channel. Check named span length and read only this tap for the statistic. The oracle generates the other taps for fixture construction only. A single F64 score vector costs twice the F32 row. The synthetic check does not establish that an E10 runtime exports these data or that a reduction happens on device.

Add a shape-only MLP control at width 6144 using one prompt x = [−1, 2, −6], m = 3. Exercise one-row and three-row tiles for this future three-position case. Distinct callback inputs are invented, independent of token IDs. Check the ledger against actual slice lengths. Exclude the toy session, fixture generation and comparator from tap-only storage. Include the full output and intermediate arrays. Treat all bytes as logical array sizes, with 64-bit exclusive ends. No model, hardware or cold-versus-streamed decoder comparison.

The synthetic TAPS table includes post_swiglu. The separate E10 POSITION_ZERO_TAPS diagnostic set does not. Fill only the named span of a synthetic image and check its start address. Decode little-endian F32 from this span. The image and reference construction are test scaffolding. The decoded row occupies 24,576 bytes and can be borrowed by either reducer. A host reducer must still read the row. Returning a summary could change transfer size only if reduction happened before the transfer.

**Borrowed callback control.** Also push the original F32 callback slice directly with one validity flag. Require exact equality to dense capture for every channel. With borrowed producer storage the additional logical arrays are two F64 vectors, one validity byte and the same prompt ends. The reducer still visits every valid channel. Compare this with the staged one-row case by subtracting the allocated F32 tile from its accounting. Drop the borrowed arm before allocating the reusable tile.

## Host results · 2027-01-01

The three arms agreed exactly in all six cases (maximum absolute difference zero). Each passed the separate analytic bound. In the single-row synthetic block test all 6,144 output channels matched the absolute F32 reference after widening. The named F32 slice alone suffices. Its 24,576 bytes cost less than the 49,152-byte F64 summary, even before charging summary scratch.

For the three-row shape control, the summary saves 24,576 payload bytes compared with the raw rows. Staging three rows raises peak tap storage by 49,152 bytes compared with dense capture. With a one-row staging tile the difference shrinks to two bytes in favor of staging, entirely from the validity flags. Direct borrowing uses the least additional storage for this shape. This does not measure bandwidth or latency.

The two payload columns exclude metadata. Peak columns count tap arrays including metadata in the [ledger](../../../crates/tetanus-engine/tests/support/activation_ledger.rs), excluding common session buffers. Dense storage is 4NW + 8W + N + 8P bytes for N valid rows, W channels and P prompts. Staged storage is 4TW + 16W + T + 8P for tile capacity T. Direct borrowing uses 16W + 1 + 8P. These logical sizes exclude allocator overhead, scalar state, and comparison copies.

```csv
layer,width,valid_rows,tile_rows,raw_payload,summary_payload,dense_peak,staged_peak,borrowed_peak
0,4,1,3,16,32,57,123,73
0,4,7,3,112,32,175,139,89
1,257,1,3,1028,2056,3093,7207,4121
1,257,7,3,7196,2056,9283,7223,4137
0,6144,3,1,73728,49152,122891,122889,98313
0,6144,3,3,73728,49152,122891,172043,98313
```

Reproduce with the test sources in this change, Rust 1.101.0 on Apple M2, arm64 macOS 27.3.1, default locked debug test profile. Deterministic inputs, no seed, model revision or evaluation split.

```sh
cargo test --locked -p tetanus-engine --test tap_comparison -- --nocapture
cargo test --locked -p tetanus-cli --test synthetic_block single_post_swiglu
```
