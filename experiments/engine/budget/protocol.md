# Fixed versus mixed precision at equal serialized size

**Hypothesis.** At the same file size, selecting two-bit or four-bit precision group by group reduces reconstruction SSE relative to fixed three-bit on a fixture with concentrated error. A homogeneous fixture may instead favor fixed precision.

Use the same invented inputs for both arms. Compare two rows at widths 128, 129 and 255 with group width 64, across four development fixtures. Within each matrix use the unsigned 32-bit LCG x ← (1664525x + 1013904223) mod 2³² with seed 0x41e051d1, and sample v = ((x >> 24) − 128)/128. Use v for the bounded fixture. For the concentrated fixture use 4v in the first group of each row and ternary sign(v) × 1/8 (when |v| > 1/2, zero otherwise) in the other groups. For the outlier fixture use 8v at the first column of each group and v/8 elsewhere. Use a zero fixture as a control. All fixtures are development data. No activation calibration, training or sealed evaluation.

Use symmetric integer ranges ±(2^(b−1)−1) at b = 2, 3 or 4. Divide maximum absolute logical weight by that limit and store the scale as little-endian binary32 rounded to nearest, ties to even. Select the nearest level at the stored scale and break code ties toward zero. Encode as sign-magnitude, except that two-bit uses the T01 map 00 = 0, 01 = +1, 10 = −1 (11 reserved). Scale rounding differs from the earlier binary16 study. No padded value enters the fit or SSE.

## Total bytes

Both formats start with a 16-byte header. Bytes 0–3 are ASCII BP01, followed by unsigned little-endian row count and column count (two bytes each), group width and layout ID (one byte each, 3 for fixed or 0 for mixed), two zero reserved bytes and the total byte count (four bytes). After the header put each row in order. Mixed rows start with a one-byte group bitmap (low bit first, four-bit selected by 1). Fixed rows have no bitmap. Each group stores all 64 codes low bits first, followed by its four scale bytes. Unused codes and bitmap bits must be zero. Pad each row with zero bytes to a multiple of eight bytes. The budget is the fixed file length, including all these costs. Mixed fills any surplus budget with trailing zeroes, reported separately. There is no alignment between groups, random-access index, duplicate layout or scratch in the serialized bytes.

Enumerate every mixed allocation (at most 256) and discard any whose header and row footprints exceed the budget. Minimize the sum of group SSE over feasible allocations. Break ties by lower used bytes, then by smaller row-major bitmap integer. This is a per-matrix, weight-only oracle with access to the same source weights as the uniform quantizer.

## Metrics and stop

Report serialized bytes, header, tags, scales, code bytes including tail bits, row alignment, trailing fill, logical padding slots, four-bit group count and SSE = Σ(w−ŵ)² over logical weights. Extra fill cannot improve the comparison. Always report a loss or tie. Run 12 pairs. Stop before interpretation if a ledger fails to sum, allocations exceed the common cap, SSE computed from decoded payloads differs from direct quantization SSE by more than 1e−9, or an exhaustive allocation check on a hand-derived fixture fails. Scores do not establish runtime cost or model quality.

## Results · 2027-01-01

[Aggregate CSV](results.csv) · [Rust experiment and wire checks](study.rs)

All 12 pairs used the same total bytes within the pair. Mixed won four pairs, lost four, and tied four. Its strongest gains were on the concentrated fixture at width 129 (SSE 3.35 versus 20.50, using 176 of 192 bytes before fill) and at width 255 (3.33 versus 18.46, using 224 of 240 bytes). At width 128 it lost on the same fixture (84.58 versus 20.44). Charging both row bitmaps and alignment left room for only one four-bit group, although two groups carried the concentrated signal.

Six mixed allocations used the entire matched budget before fill. These included both wins on outlier fixtures at widths 128 and 255. The bounded fixtures all used the full budget and lost. The zero controls tied and chose the least occupied representation, leaving 16, 48 and 48 bytes unspent. The outlier fixture at width 129 also tied with 48 unspent bytes. The CSV reports bytes occupied before fill as `used_bytes`, including the necessary metadata, code tails and row alignment, and reserved filler as `slack_bytes`.

The hand-derived 80-byte fixture exercised a negative ternary code, a four-bit nibble, two scale offsets, both row tags, partial groups and both alignment gaps. The selected two-bit/four-bit row order matched the hand-derived optimum exactly. The independent streaming decoder reconstructed all 24 payloads within 1e−9 absolute SSE agreement with direct quantization.

Run from the root with a private temporary directory.

    work=$(mktemp -d)
    rustc --edition 2024 -D warnings experiments/engine/budget/study.rs -o "$work/study"
    "$work/study" | diff -u experiments/engine/budget/results.csv -
    rm -f "$work/study"
    rmdir "$work"

Recorded with rustc 1.101.0 on arm64 macOS 27.3.1 (Apple M2), using the source introduced by this change on base `3c42dae`. The seed is defined above. No models or hardware measurements.
