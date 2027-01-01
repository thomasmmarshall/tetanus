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

## Physical results · 2027-01-01

The physical Apple M2 ran both host-only tests and the dedicated GPU calibration on `3bbe571f1bd2355594685fad8419e42d22106f99`, macOS 27.3.1 (26C91) and Homebrew Rust 1.101.0, using the locked test profile and the MSL settings above. Both pipelines reported 32 threads per SIMD group. The GPU command ran one test and completed with all 36 [aggregate rows](calibration-results.csv) and 16,110 finite FP64 comparisons. Scalar, tiled and chunked tiled outputs agreed at every cell, and all output guard cells survived. The three rows for each shape and pattern appear in scalar whole, tiled whole and tiled chunked order. All FP64 verdicts are Unchecked.

| Pattern | Max absolute error | Largest per-case RMS | Max relative error | Max error divided by sum of absolute terms |
| --- | ---: | ---: | ---: | ---: |
| Mixed | 17.3513 | 2.12242 | 1.2410 × 10⁻⁵ | 4.15835 × 10⁻⁷ |
| Cancel | 11.7071 | 1.27278 | null | 1.78814 × 10⁻⁷ |
| Residual | 16.0643 | 1.34742 | 1.77330 × 10¹⁴ | 1.68594 × 10⁻⁷ |

An independent host replay regenerated the 24 frozen input digests and accumulated each dot product in increasing K order using C `fmaf(a[k], w[k], sum)` from initial FP32 zero. It used an independent compensated summation of FP64 products for the reference. The replay reproduced all reported maximum absolute and relative errors and worst absolute coordinates exactly. Per-case RMS agreed within 10⁻¹² relative. The calibration did not export GPU values per cell, so this comparison is at the aggregate boundary.

The two residual outliers occurred at different coordinates in the 33×31×65 case:

- At token 9, row 14, the largest absolute residual error was 16.0643. The analytical FP64 residual was approximately 0.000102605 while the sum of absolute products was about 1.13175 × 10⁸. The error divided by that term sum was 1.41942 × 10⁻⁷.
- The replay located the largest relative error at token 17, row 17. It returned about 1.88797 for a reference of −1.06467 × 10⁻¹⁴. Dividing by that near-zero reference gives a relative error of 1.77330 × 10¹⁴. Dividing the same absolute error by the sum of absolute products, 3.35045 × 10⁷, gives about 5.635 × 10⁻⁸.

Identical accumulation order produces the same cancellation loss in all three GPU paths. Relative error near a zero reference is strongly affected by the denominator. Absolute error still matters for what consumes the projection. These observations do not establish an acceptance bound for real-model tensors. The numerical owner retains the tolerance decision. Seed 29 remains unused.
