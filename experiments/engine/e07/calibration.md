# E07 dense FP32 calibration

This calibration follows the [exact projection screen](protocol.md). The hypothesis is that scalar, tiled and chunked tiled projections give the same FP32 outputs and that their errors against an independent FP64 reference vary with input scale and cancellation. The result for FP64 comparison is **Unchecked** until the numerical owner freezes absolute and relative tolerances.

## Fixtures

Use one SplitMix64 stream seeded with 17. Visit the shapes below in order and visit Mixed, Cancel and Residual in that order within each shape. For each family generate activations first, then weights, both in logical row-major order. Advance the stream once per valid element, including positions overwritten by the cancellation construction. Padding consumes no random words. Form each FP32 value from sign bit 63, exponent field `115 + ((word >> 23) & 0xff) % 25`, and the low 23 fraction bits.

| Tokens | Output rows | Reduction width |
| ---: | ---: | ---: |
| 15 | 16 | 17 |
| 16 | 17 | 15 |
| 17 | 15 | 16 |
| 33 | 31 | 65 |

Use activation, weight and output strides of `K + 3`, `K + 5` and `N + 7` FP32 elements, respectively. Give all three bindings a three-element prefix. Fill input prefixes and inter-row padding with the quiet NaN bits `0x7fc00000`. Trim both input allocations after the final logical element. Initialize logical output positions to NaN and put a finite sentinel in the prefix, every row's trailing padding and the final extra element.

Mixed uses the generated values directly. In each Cancel and Residual row, take `m = floor(K / 2)` and copy activation indices `0..m` to `m..2m`. Set the unpaired activation to zero for odd K. For weights, write the negatives of `0..m` into `m..2m`. In Residual only, move the first coefficient of the second half, `W[m]`, one representable FP32 step toward positive infinity. Its unperturbed value is nonzero and normal. The exact real Cancel dot product is zero, and the Residual dot product equals `A[0] × (W[0] + W[m])`.

Use FP64 products of the stored FP32 operands and Neumaier summation for Mixed. For Cancel and Residual, sum opposing FP64 products pairwise before accumulating and check the reference against the analytical residual. Require the magnitude of each nonzero perturbation residual to be at most 2⁻²⁰ of the sum of absolute term magnitudes. This checks fixture construction. Reserve seed 29 for a separate development set after tolerance freeze.

## Controls and acceptance

Exercise the scalar kernel whole, the tiled kernel whole and the tiled kernel in 16-token chunks. Use the same Metal source, FP32 arithmetic, reduction order, MSL 2.4, explicit `fma` and fast math disabled. Require finite outputs and numeric equality between these GPU paths, allowing either sign of zero. A mathematically zero reference does not require the GPU to return zero. Stop on the first output or padding failure, variant mismatch, invalid fixture or Metal failure.

For each shape, pattern and path, report output count, max and RMS absolute error, the first worst token and row, max relative error over nonzero references and max absolute error divided by the sum of absolute term magnitudes. Undefined aggregate ratios are `null`. Report absolute error for zero references. The shared comparison checks finiteness and collects statistics with no FP64 acceptance bounds. Retain raw diagnostics locally. The planned series has 36 rows and 16,110 logical output comparisons to FP64, excluding guard cells.

## Reproduction and release

Run the host preflight on the Mac with the locked test profile. The hash export uses the system `shasum` utility and covers complete uploaded little-endian FP32 buffers, including prefixes and padding. Require all 24 digests to match the [frozen input manifest](calibration-inputs.csv) before asking the coordinator for a physical slot. Keep this host preflight separate from the GPU command.

```sh
cargo test --locked -p tetanus-cli --test metal_prompt calibration::prompt_calibration_fixtures_have_finite_references -- --exact
cargo test --locked -p tetanus-cli --test metal_prompt calibration::prompt_calibration_input_hashes -- --exact --ignored --nocapture
```

After an explicit grant, from the frozen revision on the physical M2:

```sh
cargo test --locked -p tetanus-cli --test metal_prompt calibration::prompt_projection_fp32_calibration -- --exact --ignored --nocapture
```

Require one executed test and all 36 report rows. Record the revision, macOS and Rust versions, device and pipeline execution widths. This is a numerical calibration without model inference, timing or a development verdict.

## Status

The physical Apple M2 passed both host-only tests on macOS 27.3.1 (26C91) with Homebrew Rust 1.101.0. The input manifest contains all 24 checked operand digests. Physical calibration is pending.
