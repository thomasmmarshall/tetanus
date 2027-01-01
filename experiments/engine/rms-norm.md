# Qwen3 FP32 Metal RMS normalization

The same row operator handles the token-wide RMS norms and the per-head Q and K norms. For row `t`, channel `i`, shared gain `g_i`, width `D` and positive epsilon, the output follows this equation.

\[
y_{t,i} = g_i x_{t,i} / \sqrt{\epsilon + \frac{1}{D}\sum_{j=0}^{D-1} x_{t,j}^{2}}.
\]

For hidden-state normalization, use one row of hidden width per token. For Q and K, flatten contiguous token-head-channel storage into independent rows of head width. Use the query gain for the query rows and the key gain for the key rows. Q and K norms occur after projection and before RoPE. This operator consumes a bound view and leaves model binding, command submission and numerical acceptance to the runtime.

## Arithmetic and memory

The Metal kernel dispatches one full SIMD group per row. It reduces the maximum magnitude `m`, then takes the binary exponent `e` from `frexp(max(m, sqrt(epsilon)))`. It reduces the sum of squares of the scaled activations `x_i × 2^(-e)` and factors (\epsilon 2^{-2e}) into the scaled mean. It combines the activation and gain significands and applies their exponents together at the final write. This prevents a representable small channel from being discarded before a compensating large gain and avoids squaring the unscaled large activations.

The baseline costs three logical input visits, one gain read and one output write per channel, two SIMD reductions per row and exponent operations in the input and output passes. It declares and requires zero static threadgroup storage and allocates zero global scratch. These are source-level costs and do not estimate observed memory traffic or throughput.

`RmsShape` has separate positive row strides measured in FP32 elements. The encoder checks each resource's device, aligned byte offset, allocation span and output overlap in the same buffer object. The runtime orders dependencies, keeps resources resident and ensures disjoint output even for distinct buffers sharing storage. Inputs and gains are finite. Epsilon must be positive and normal. The caller must keep each mathematical output magnitude at or below `f32::MAX / 2`, leaving headroom for FP32 rounding during rescaling. The encoder validates layout and epsilon without reading GPU-resident values. Subnormal inputs or outputs can be flushed to zero on Metal. The kernel provides no subnormal parity guarantee.

An independent review found that an output near the finite FP32 limit could become infinite after rounding the scaled result. The original synthetic screen had extreme inputs but kept its outputs well away from that boundary. The new host control fixes `D = 1`, `x = 0x1.620c3ap-1`, gain `f32::MAX` and epsilon `f32::MIN_POSITIVE`. Its mathematical output fits FP32. A concrete rounded reciprocal RMS can round the scaled output up to 1, and rescaling by 2¹²⁸ then overflows. This control belongs outside the supported domain.

The separate host witness `[MAX, MIN_POSITIVE]` with gain `[1, MAX]` and epsilon `1e-6` is within the supported output range. Its smaller channel is approximately 1.66 × 10⁻³⁸, which is normal. Materializing `MIN_POSITIVE / MAX` in FP32 before applying gain would round to zero. The shader keeps that channel's significand and exponent separate until the final scaling. The registered GPU fixture exercises the same mechanism with different normal input and gain magnitudes.

## Synthetic screen

**Hypothesis.** The scaled GPU operator yields finite outputs and agrees numerically with an independent unpacked FP64 calculation over each logical row. The CPU reference widens inputs before squaring and directly divides by the FP64 RMS before applying gain. The host controls check a hand-computed result and require detectable deviations when heads are flattened into one row, gain coordinates are shifted or epsilon is omitted.

The GPU screen checks a dyadic result, zero rows, widths 1, 31, 32 and 33, and the hidden, query-head and key-head layouts for one and three tokens. Standard fixtures use moderate mixed signed activations and gains. The extreme fixture mixes very large and small normal inputs and applies a large gain to a small channel. It requires that channel to remain positive and normal. Inputs use nonzero offsets and NaN padding. Logical output slots start as NaN and other output cells retain numeric guards. Invalid epsilon, short gain, misaligned output and overlaps with input or gain must be rejected before dispatch. No random seed or model data is used.

Use the locked default test profile on physical Apple Silicon. The shader uses MSL 2.4 with fast math disabled, explicit FMA for the sum of squares and FP32 SIMD reductions. Stop at the first failed exact anchor, invalid binding admitted, nonfinite output, guard change, failed command or lost extreme channel. Report count, maximum absolute error and RMS against FP64 as Unchecked until the numerical owner freezes the relevant tolerance. Later integration checks named pre-RoPE Q and K norms and the full request trace separately.

```sh
cargo test --locked -p tetanus-cli --test metal_norm
# After the coordinator grants an exclusive physical slot:
cargo test --locked -p tetanus-cli --test metal_norm gpu::rms_norm_synthetic_screen -- --exact --ignored --nocapture
```

The second command must execute one test, report the device and pipeline execution width, and emit the per-shape error data. Keep diagnostics local. No performance, energy or model-parity claim follows from this screen.

[Prior work](../../docs/prior-art.md#qwen3-metal-rmsnorm--2027-01-01)

## RMSNorm · 2027-01-01

The physical Apple M2 completed the RMSNorm synthetic screen at `a7e46ca62e036425eb4a4affdab718bd3e33d9fa`, on macOS 27.3.1 (26C91) and Homebrew Rust 1.101.0. The locked Cargo test profile ran exactly one dedicated test and reported a SIMD execution width of 32. The Metal runtime compiled MSL 2.4 with fast math disabled. The synthetic cases used no model or seed.

The test emitted 13 rows and checked 20,718 finite outputs against FP64. The hand-calculated anchor and zero rows matched exactly. Output prefixes, suffixes and padded row tails retained their sentinels. The extreme fixture's small channel remained positive and normal. The encoder rejected all six invalid cases before dispatch, covering zero/subnormal epsilon, short gain, a misaligned offset and overlap with either read buffer.

| Fixture | Rows | Width | Outputs | Max absolute error | RMS absolute error |
| --- | ---: | ---: | ---: | ---: | ---: |
| `exact` | 1 | 2 | 2 | 0 | 0 |
| `zeros` | 2 | 3 | 6 | 0 | 0 |
| `one_channel` | 2 | 1 | 2 | 2.3323182829493305E-8 | 1.8438548839203433E-8 |
| `tail31` | 2 | 31 | 62 | 1.4500977374432011E-7 | 3.755559411629739E-8 |
| `width32` | 3 | 32 | 96 | 1.2849424768646145E-7 | 3.837536187342825E-8 |
| `tail33` | 2 | 33 | 66 | 1.1664629240293323E-7 | 3.192057297190641E-8 |
| `hidden_t1` | 1 | 2048 | 2048 | 1.8263277068442108E-7 | 3.9489019266783026E-8 |
| `q_t1` | 16 | 128 | 2048 | 2.223286390545809E-7 | 3.5155425408435845E-8 |
| `k_t1` | 8 | 128 | 1024 | 2.1483734702343327E-7 | 3.6311765023526025E-8 |
| `hidden_t3` | 3 | 2048 | 6144 | 2.502876732535242E-7 | 4.7436027027098206E-8 |
| `q_t3` | 48 | 128 | 6144 | 2.5396353020568085E-7 | 3.3466220615300715E-8 |
| `k_t3` | 24 | 128 | 3072 | 2.223286390545809E-7 | 3.71055459340373E-8 |
| `extreme` | 2 | 2 | 4 | 1.2101617152815436E-8 | 6.050808576407718E-9 |

The largest absolute error was 2.5396353020568085E-7 on the synthetic three-token Q head layout. The largest per-fixture RMS error was 4.7436027027098206E-8 on the three-token hidden layout. All 13 FP64 verdicts were Unchecked. The registered fixtures' mathematical outputs are well inside the later half-FP32-maximum domain limit. The largest conservative absolute output bound is √2 × 2¹²⁰ for the extreme fixture, about 0.56% of the finite FP32 maximum. The shader and registered inputs did not change when the upper-limit contract was narrowed. This execution did not check model parity, derive an acceptance tolerance or measure throughput.
