# E16 · Synthetic SwiGLU compaction

## Protocol

For each row-major, bias-free layer use one ordered retained-coordinate list `R`. The compact gate and up matrices take rows `R`, and the compact down matrix takes columns `R`. With `g = W_gate x`, `u = W_up x` and `h_j = SiLU(g_j) u_j`, the dense control sets `h_j = 0` outside `R` before multiplying by `W_down`. The hypothesis is that the compact projection gives the same output within the frozen per-element bound of `1e-12 + 1e-12 * abs(dense_output)` for these f64 fixtures, including when the order of summation changes.

Use the same deterministic parent weights and inputs for both arms. Compare identity, one removed group, non-consecutive ragged retention, a seeded permutation subset, and reordered retention. Check exact copied rows and columns on a small asymmetric example and compare an unmasked control to ensure removal has a measurable effect. Reject duplicate, empty and out-of-range lists, incompatible widths, and nonfinite outputs. Stop on any mismatch or ambiguous mapping.

Separately validate down-projection group compatibility for a synthetic packed ternary fixture. Copy whole blocks, including their raw scales, and verify decoded signs, original scale bits and padding counts exactly. A short source block can only become an equally short final destination block. Reject any coordinate order that would regroup codes or change scale assignment. Gate and up compaction selects whole rows, so their packing along the input dimension is preserved.

The tests serve as the reproducible fixture source. The synthetic parent is versioned with the fixture definition in Git and the frozen coordinates are in the tests. There is no model parent or digest, calibration set, sealed set, plot or timing run. The commands use the locked workspace with the standard Rust debug test profile.

## Results

All five fixtures passed with Rust 1.101.0 on an Apple M2 (arm64, macOS 27.3.1). The f64 comparison exercised 40 pairs across synthetic hidden widths 3 and 5 and intermediate width 12. The exact copy check reduced the three projection payloads from 144 to 96 bytes. The two-row packed down projection reduced payload from 108 to 72 bytes. Its total tail padding was 94 code slots in each layout, with the same four selected raw scale patterns. Expanded signs and packed matrix-vector outputs matched exactly. The rejection fixtures passed for partial or internally reordered groups, a misplaced tail, invalid coordinates and invalid inputs.

Reproduce with `cargo test --locked -p tetanus-reference compaction`. Random selection uses Python's `random.Random(16).sample(range(12), 5)` and the drawn coordinates are stored in the tests. The fixture source Git blob is `fbb9d9259ace93ab03ac0c442c1edc2c8607235e`.
