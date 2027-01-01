# Qwen3 1.7B CPU runtime comparison

On 2027-01-01, the physical 8 GB Apple M2 ran the [frozen protocol](protocol.md) under macOS 27.3.1 (26C91) with Apple clang 21.0.0 (clang-2100.3.34.2). Probe revision `4ca6cd4` and the Rust measurement revision `b2c521c` share runtime directory tree `e7f313cca59bbc5543ac923407ca9e24203b2556`. All four processes read the same manifest-verified Q4_K_M checkpoint. Each comparison covers 1,063,552 logits across seven positions. No sampling or random seeds were involved.

## Full batch versus one token at a time

Both paths chose the same top token at all seven positions. All three calibration rows were identical. On the four-token development input, the largest absolute logit difference was 0.872 and the largest row RMS was 0.214. At position 1 (zero-based), four of the top five tokens matched. All five matched everywhere else. Even with the same runtime and weights, these two execution modes can give different scores.

## Rust versus full batch

The Rust scalar implementation agreed on the top token at 3/3 calibration positions and 4/4 development positions. That meets the predeclared top-token hypothesis. At every position only four of the top five tokens matched. The largest absolute difference was 2.910 on calibration and 1.578 on development. Differences in quantized kernel arithmetic could contribute, but this comparison does not isolate a cause. See the [matched-arithmetic comparison](../results.md) for the independent numerical check.

See the [per-position measurements](agreement.csv). The full batch is the control for both comparisons. These two short inputs do not establish agreement on longer contexts or generated text.

## Resource observations

| Input | Full batch swap-out pages | Stepped swap-out pages |
| --- | ---: | ---: |
| Calibration | 0 | 0 |
| Development | 0 | 0 |

Before inference the first attempt failed to create a Metal command queue (zero swap-out pages). After explicitly excluding offload devices, the native log for all four processes showed CPU compute buffers and no Metal context initialization. These counters are system-wide. No timing comparisons were made.
