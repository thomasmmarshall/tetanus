# E07 · Dense FP32 prompt validation rule

**Preregistration, 2027-01-01.** This freezes the numerical rule for the dense [projection control](protocol.md). Seed 17 is calibration only. Seed 29 remains ungenerated. Record the generator, shapes, strides, chunk boundaries, build flags and negative controls in a separate implementation change before any development run. A physical slot is still required.

## Hypothesis and scope

For the same finite stored FP32 operands, the scalar, tiled and chunked tiled kernels should reproduce the same ordered FP32 fused multiply-adds and satisfy an absolute error bound against a second, compensated FP64 calculation. The two checks address different failures. An incorrect index can pass a loose error bound. A shared FP32 rounding path can lose most of a small result to cancellation.

Apply only to positive K, round-to-nearest ties-to-even, explicit fused multiply-add and fast math disabled. Require finite inputs and intermediates in the normal range or zero, including products and partial sums. Padding sentinels are outside the logical domain. Stop on overflow, underflow, unexpected subnormal arithmetic, a missing write or an unsupported arithmetic mode. Record compiler, device, Metal language and pipeline configuration. Changing reduction order, reassociating terms or enabling fast math requires a separately reviewed rule.

## Two independent checks at every output

Use the logical token t and output row r. Read each stored activation xᵢ and weight wᵢ at its own declared stride and offset. Exclude padding and tile fill. Validate every output of every variant and chunk, including tails.

1. Implement a separate scalar CPU loop with accumulator +0. For i from 0 through K−1, evaluate `acc = fmaf(x[i], w[i], acc)` with one FP32 rounding. Require exact equality with each GPU output and between variants. Allow either sign of zero. Never infer this condition from matching maxima, RMS errors or checksums.
2. Widen both operands before multiplying. Each product pᵢ is exact in FP64 under the stated range. Use Neumaier compensated summation over pᵢ in ascending order to obtain R. Compute A = Σᵢ |pᵢ| independently of the signed sum. Use an upper bound A⁺ for the comparison. Start at zero, skip zero terms and round each positive update upward (for example, take the next FP64 value toward +∞ after a nearest-rounded addition). Preserve exact zero when all terms vanish.

For γₙ(u) = nu / (1 − nu), require nu < 1 for both terms. For every GPU output y require

```text
|y − R| ≤ (γ_K(2⁻²⁴) + γ_(4K+4)(2⁻⁵³)) × A⁺.
```

Evaluate the right side conservatively, using upward rounding or exact rational arithmetic with one final upward rounding. Check the difference without rounding it down across the boundary, using exact arithmetic if ambiguous. If A = 0, require numerical zero from both references and every GPU path. Report undefined ratios as null. When R = 0 but A > 0, apply the same absolute bound and retain the absolute error. Cancellation alone does not require an FP32 result of zero.

The first term budgets one rounding per FP32 fused operation. The second is an engineering allowance for the FP64 reference. This is a condition-aware screen, without a formal verification claim. Large A can permit a large absolute error even when R is tiny. Passing does not establish small output-relative error, packed decode accuracy, an attention tolerance or E10 acceptance.

## Evidence and stop rule

Before releasing development data, test the checker with invented values for a one-ULP ordered mismatch inside the absolute budget, exact zero and signed zero, cancellation with nonzero A, a bound violation, invalid arithmetic and a missing tail. Exercise each check independently. Stop on any missed negative control.

Stop on the first failing development output or device, layout or sentinel error. Retain the case, variant, chunk, token, row, K, CPU and GPU values, R, A⁺, bound and failure reason. For each completed case and variant report full count, maximum absolute error, RMS and first worst coordinate with its scale and bound. Preserve zero-reference and near-zero residual errors separately. Keep aggregate evidence and input hashes with the protocol and raw traces local. No truncation, fitting, threshold changes or selective retries on seed 29.

[Prior work](../../../docs/prior-art.md#ordered-dense-prompt-validation--2027-01-01) · [Shared validation](../metal-validation.md)
