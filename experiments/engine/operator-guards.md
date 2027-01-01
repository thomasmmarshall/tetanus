# E05 packed decode and E07 attention · Numerical preregistration

**2027-01-01 · Rules only.** The [decode](e05/float-results.md) and [attention](e07-attention.md) calibration observations remain Unchecked. This protocol fixes two operator screens. It makes no model-level or performance decision. See the [dense prompt rule](e07/dense-guard.md) for the separate ordered-FMA control.

## Release boundary

Keep seed 29 ungenerated. Before generating development data, review and freeze this protocol, the generator source and its hash, fixture families, traversal, salts, expected shapes and counts, device configuration, compiler flags, checkers and negative controls. After generation, check disjointness against calibration and freeze the actual input digests before device execution. Stop on collisions or any unregistered change. Require a separate physical queue grant. Do not adjust the rule, reorder inputs, truncate or selectively retry after observing development outputs.

Use the locked test profile, MSL 2.4, fast math off and 32-lane SIMD groups. Check pipeline width at dispatch. Record device, OS, toolchain, source SHA, flags, hashes and control outcomes. Reject missing or repeated cases, fallback, invalid bindings, incomplete writes, corrupt padding, command errors and nonfinite logical results before scoring.

## E05 · Native K blocks

Hypothesis: packed and independently materialised projections each stay within an absolute error budget derived from the number of operations along a reduction path. Test Q4_K and Q6_K separately using the [registered format and scale families](e05/float-calibration.md). Require positive dimensions and K divisible by 256. For every stored row, compare every decoded FP32 coefficient from the candidate unpacking against the pinned independent GGML row decoder **before** scoring dot products. Require exact decoded values, including in cancellation pairs. A passing dot product cannot establish this prerequisite.

Use round-to-nearest ties-to-even and separate FP32 products and additions, with contraction off. Require normal-range arithmetic or zero, including intermediate products and sums. A binary16 scale may be subnormal in storage if conversion to FP32 preserves its value exactly. Stop if arithmetic assumptions fail.

For stored FP32 activations x and independently decoded FP32 weights w, form exact widened products pᵢ = xᵢwᵢ in FP64. Compute R by compensated FP64 summation. Bound A = Σ |pᵢ| from above by A⁺, starting at zero, skipping zeros and rounding every positive update upward. Preserve A⁺ = 0 when all terms vanish.

| Candidate | n | Additional condition |
|---|---:|---|
| Packed | K/32 + 32 | Exactly one SIMD group per row. Each lane visits K/32 products. |
| Materialised | K + 1 | Require exact per-output agreement with independent CPU serial FP32 from +0 in ascending column order, rounding the multiply and add separately. Allow either sign of zero. |

The packed budget counts one multiplication, up to K/32 lane additions and at most 31 combining additions per term. It assumes `simd_sum` combines partials using ordinary FP32 additions. This is an engineering assumption about the reduction, without a guarantee of a specific tree. The serial budget allows one product and K additions. Do not transfer either budget to a different reduction, format or compiler mode.

For γₘ(u) = mu/(1 − mu), require mu < 1. Check each output y independently:

```text
|y − R| ≤ (γ_n(2⁻²⁴) + γ_(4K+4)(2⁻⁵³)) × A⁺
```

Use upward rounding throughout the bound or exact rational evaluation followed by upward rounding. Avoid rounding down the left side across a boundary. For A = 0 require exact numerical zero and report normalized error as null. For R = 0 but A > 0 retain the absolute error. Strong cancellation can still lose small results. Neither agreement between paths nor a calibration maximum replaces the checks.

## E07 · Bounded causal attention

Hypothesis: the FP32 online recurrence with explicit FMA and precise exponential stays within a fixed empirical tolerance of explicit causal scores computed in FP64 from the stored FP32 Q and binary16 K and V. Require the following [calibrated families](e07-attention.md) and no other score or scale regime.

- Mixed cases use four queries at absolute positions 125–128 of 129, four query heads, D in {1, 31, 32, 33, 128, 256} and four KV heads at D = 31 or two otherwise. Preserve the registered lookup table, Q scale schedule (64 or 1/64), K scale and Q·K/√D score construction.
- The paired residual case uses D = 33, four query heads and two KV heads at position 4 of six. Preserve Q magnitude 1/64, the paired signed unit and magnitude-two keys, opposing values, the stored 2⁻¹¹ residual and the neutral unpaired visible value. Confirm the oracle magnitude is in [2⁻¹⁴, 2⁻¹²) for each designated target.
- Require |V| ≤ 2 at every **visible** key. The registered future sentinel 16 must remain masked. Run the exact grouping, future-perturbation and position-sensitive whole-versus-chunk controls separately. Require bitwise invariance where specified by those controls.

With u = 2⁻²⁴, require every finite output to satisfy |y − R| ≤ 4u(1 + |R|). For premarked representable nonzero residual targets also require a nonzero output with the reference sign. This absolute floor exceeds the largest observed calibration error by about four times. The rule is empirical and restricted to these synthetic families. It gives no bound for arbitrary logits, longer contexts, altered layouts or other precisions.

## Required evidence

Exercise planted decode faults, a misplaced causal boundary, wrong KV grouping, a lost residual, a missing output and a bound violation on invented controls before release. Stop at the first missed fault or development failure. Preserve its case, path, coordinates, actual value, reference and limit. For each completed case report full count, first worst coordinate, maximum absolute and RMS errors, plus A⁺ for decode and residual errors for attention. Keep every completed aggregate row and the stop reason, including negative results. Keep raw traces local.

[Prior work](../../docs/prior-art.md#packed-and-attention-numerical-rules--2027-01-01) · [Shared comparison procedure](metal-validation.md)
