# Synthetic activation readback oracle

Hypothesis. A full row-major FP32 readback of one synthetic layer can recover the equal-prompt mean absolute channel values and serve as an independent control for a bounded reducer.

For channel c, calculate the sum of |a[r,c]| over valid rows in each prompt, divide by that prompt's valid row count, then average the prompt means. Widen stored FP32 values to FP64 before arithmetic. Prompt ends are exclusive physical row indices. A validity flag identifies each row. Padding can appear anywhere in a prompt and its values do not enter the calculation.

Use widths 4 and 257. Each fixture has three prompts of four physical rows, with 1, 2 and 4 valid rows respectively. For channel c, valid magnitudes are (2+c), (4+c, 8+c) and (1+c, 3+c, 5+c, 7+c). Alternate signs within each prompt. Fill padding with NaNs. The expected equal-prompt mean is 4+c at every coordinate. The token-pooled mean is 30/7+c. Move the valid rows among padding and repeat the check.

Use a separate two-row control with finite, opposite-sign FP32 maxima to detect summation in FP32. Reject nonfinite valid elements with their physical row and channel. Reject zero width, inconsistent shape, empty prompts, all-padding prompts and invalid prompt boundaries, including a boundary beyond the trace. These hand-written controls are synthetic development. There is no calibrated tolerance, random seed, model revision, timed run or sealed evaluation.

The metric is the maximum absolute error across fixture channels. Require exact equality. Stop on the first mismatch, invalid acceptance or inconsistent diagnostic. Run `cargo test --locked -p tetanus-reference activation_readback::` in the debug profile. The oracle covers reduction of supplied activation values.

## Host result

Three controls passed on Apple M2 with Rust 1.101.0 in the debug profile using the implementation in this change. All 522 planted output comparisons matched exactly across the two widths and two padding layouts. The maximum absolute error was zero. The oracle allocates a single FP64 result vector and uses scalar scratch while borrowing the trace and its metadata.
