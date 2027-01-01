# Synthetic low-bit reconstruction study

**Hypotheses.** Fitting the ternary scale to each group reduces squared error relative to absolute-mean scaling. Upgrading the groups with the largest squared-error reductions improves the fitted ternary control at lower payload than uniform four-bit. Smaller groups should fit a constructed narrow outlier group better, but an extra group or scale may offset that advantage in size.

Use three deterministic synthetic weight families and the same weights for every arm. For each family, build 8 rows at K = 128, 129 and 255. Reinitialize the 32-bit LCG to 0x71c05e01 for each matrix and draw one unsigned state per weight using state ← 1664525 × state + 1013904223 (mod 2³²). Let x = ((state >> 24) − 128)/128. Use x for the bounded family. For the outlier family use 8x at column 0 modulo 64 and x/8 elsewhere. For the ternary control use sign(x) × 1/2 when |x| > 1/2 and zero otherwise. All inputs are synthetic development fixtures. There is no separate activation calibration, training or sealed set.

## Arms

Split each row into contiguous groups of 64 or 128, keeping only logical weights in the fit. All scales are finite nonnegative IEEE binary16 rounded to nearest with ties to even. The code minimizes pointwise absolute distance at the stored scale and breaks ties toward zero. For a zero scale, use all zero codes.

- **Ternary mean.** The scale is mean(|x|) within the logical group. Use T01 codes and layout: 00 = 0, 01 = +1, 10 = −1, and 11 is reserved.
- **Ternary fit.** Sort magnitudes descending. For each prefix of length k, find the binary16 scale nearest the prefix mean. Score by the squared reconstruction loss at that scale after nearest-code selection. Keep the scale with least loss, breaking ties toward the smaller scale. Include scale zero. At any fixed scale nearest ternary assignment selects a magnitude prefix. For a fixed prefix the unconstrained scale optimum is its mean, so searching the rounded optima and reassigning codes covers a global minimum over stored scales.
- **Symmetric four-bit control.** Scale = max(|x|)/7. Use levels −7 through +7, with magnitude in low three bits and sign in the high bit of each nibble. Reject negative zero. This is a synthetic control with per-group scales and zero point zero.
- **Mixed.** Start from fitted ternary. Compute each group's raw SSE reduction from switching to four-bit at the same group width. Upgrade at most floor(total groups/4) groups with strictly positive reductions, largest first. Break ties by row-major group order. Each upgrade costs G/4 extra bytes at the same G. This is a weight-only allocation scored on the same matrix it encodes.

## Layout and ledger

For uniform arms, concatenate groups in row-major order. Mixed rows start with ceil(H/8) bitmap bytes for H = ceil(K/G) groups, low bit first, with one indicating four-bit. After the bitmap, put groups in their usual order. Pack each group's codes low bits first, followed by its two little-endian scale bytes. Padding codes and spare bitmap bits are zero. No rows share a group. Row lengths can vary in mixed storage. Readers traverse sequentially. The dimensions, arm and group width are supplied separately. The payload excludes external descriptors, random-access offsets, extra alignment, scratch and duplicate layouts.

Count code bytes, scale bytes, bitmap bytes and nonlogical code slots separately. For a matrix with R rows and M upgraded groups, the mixed byte count is R × H × (G/4 + 2) + R × ceil(H/8) + M × G/4. Divide total bytes × 8 by R × K for effective bits per logical weight.

## Metrics and stop condition

Report weight SSE = Σ(x − reconstructed x)² and source energy = Σx². Relative L2 = √(SSE/source energy), or zero for a zero source and zero error. Score logical columns only. Report max absolute weight error alongside SSE and relative L2. Verify stored bytes and metrics with an independent implementation. Use the four-bit control to report the observed error gap, including cases where the mixed bitmap adds bytes without reducing error.

Run one fixed grid of 72 comparisons. Stop before interpreting any comparison if serialized bytes, the padding ledger, or reconstructed errors disagree with the independent checker. Require fitted ternary SSE ≤ mean ternary SSE and mixed SSE ≤ fitted SSE within 1e−10 numerical tolerance. Report a capacity/error result only. No hardware performance, runtime integration, model quality, timing or energy is measured.

## Results · 2027-01-01

[Aggregate CSV](results.csv) · [Rust encoder](study.rs) · [Independent Python verifier](verify.py) · [Prior work](../../../docs/prior-art.md#synthetic-grouped-low-bit-reconstruction--2027-01-01)

The verifier independently derives the expected scale and codes, decodes the actual byte stream, checks spare bits and tail codes, and recalculates the ledger and all metrics. It agreed on all 72 records. A fixed 65-column T01 byte fixture checks signs, the zero tail, and the little-endian scale after each code block. The verifier rejects the reserved ternary code even in padding.

For K = 128 and group width 64, each cell gives the payload bytes and relative L2 error for the same matrix.

| Synthetic family | Ternary mean | Ternary fit | Mixed | Four-bit |
| --- | ---: | ---: | ---: | ---: |
| Bounded | 288 / 0.3937 | 288 / 0.3323 | 360 / 0.2820 | 544 / 0.0696 |
| Outliers | 288 / 0.9693 | 288 / 0.1109 | 360 / 0.1007 | 544 / 0.0997 |
| Ternary | 288 / 0.5174 | 288 / 0 | 296 / 0 | 544 / 0.000244 |

Fitting reduced SSE in all 18 matched comparisons at the same payload. Mixed reduced fitted SSE in 12. In the six exact ternary controls it used no upgrades and paid eight additional bitmap bytes. Four-bit gave lower error than mixed for every bounded matrix. At K = 129 and 255 with group width 64, mixed had slightly lower SSE than uniform four-bit on the outlier family while occupying 520 versus 816 bytes and 680 versus 1,088 bytes, respectively. It left groups in ternary where switching to the prescribed four-bit scale would not improve them. Uniform four-bit had a small error on the exact ternary family because rounding 0.5/7 to binary16 makes the reconstructed endpoint differ from 0.5.

At K = 129 the 64-weight layout used 63 padded slots per row versus 127 in the 128-weight layout. Fitted ternary was 432 versus 544 bytes and reduced outlier-family relative L2 from 0.1893 to 0.1061. At K = 128, using 64 instead of 128 weights per group required an extra scale per row and added 16 bytes to the fitted payload.

Run from the repository root.

    work=$(mktemp -d)
    rustc --edition 2024 -D warnings -O experiments/engine/lowbit/study.rs -o "$work/lowbit"
    python3 -B experiments/engine/lowbit/verify.py "$work/lowbit"
    rm -f "$work/lowbit"
    rmdir "$work"

Recorded on Apple M2, arm64 macOS 27.3.1 with rustc 1.101.0 and Python 3.9.6, from the experiment files introduced in this change on base `38c1dc4`. The seed is fixed above. No model, model revision, accelerator or performance measurement was involved.
