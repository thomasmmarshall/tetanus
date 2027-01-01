# E16 · Can compact down rows reuse the source scales?

Synthetic protocol only. [Phase 2A](../001/diagnostics-results.md) remains at 0/20 against 16/20. No parent pruning, training, evaluation release or hardware work follows from passing these checks.

## Freeze the comparison

For each candidate archive the synthetic generator revision, fixture digest, seed or explicit values, split, unchanged attention and KV settings, source format and [planner](../phase2b/protocol.md) metadata. Record per layer the original width N, hidden width H and ordered, distinct, zero-based source indices I of length W in 1…N. Reject missing layers, duplicates and out-of-range indices before slicing. Preserve the planner output and record any permutation separately.

Compare dense masking after SwiGLU, physical gather and zero-padded gather on identical inputs. Compact slot j uses gate and up row I[j] and down column I[j]. Compare selected preactivations, products and down outputs. Keep the original reduction order as a control for permutations. An aligned width that changes membership starts a new candidate with its own masked control. Route changed membership and requantisation separately to E18 if released.

## Exact scale test

Hypothesis. For [T01](ternary.md) with unchanged group size G and fixed signed codes, one destination scale can preserve every selected value exactly if and only if all nonzero codes in that row group require the same numerical source scale. Check G = 64 and 128 separately.

For each down row r and destination group b, collect the stored binary16 scales s[r, floor(I[j]/G)] for real slots with floor(j/G) = b and source code q[r,I[j]] ≠ 0. Since q is ±1 there, equality of q × s forces equality of scales. Zero codes impose no constraint. Copy the first required scale when all agree. For an unconstrained group copy the first real slot's scale or use +0 for padding alone. Preserve source scale bits and group IDs in provenance, including signed zeros. Require original bytes for identity round trips. Check invalid codes, nonfinite or negative scales and nonzero tail codes before gathering.

With N = 2G, W = G, one row and all codes +1, use these deterministic controls for both G. Ranges exclude their upper endpoint.

| I | Source scales | Exception | Expected |
|---|---|---|---|
| [G, 2G) | 1, 2 | none | copy 2 |
| [1, G+1) | 1, 2 | none | incompatible |
| [1, G+1) | 1, 1 | none | copy 1 |
| [1, G+1) | 1, 2 | source code at G is zero | copy 1 |
| [1, G+1) | 1, 0 | none | incompatible |

The second case requires both 1 and 2 even though the retained width is aligned. Record conflicts per row group and the first witness pair. Stop the lossless arm at incompatibility. A new fitted scale requires a separate requantisation arm. A source-group lookup requires a separate layout with charged metadata.

## Evidence for E17

Require exact codes, ordered maps and independent decoded values using the actual rounded scales. Stop on any unexpected verdict or mismatch. Before any floating runtime comparison, calibrate each operation and precision on separate near-zero, mixed-sign and cancellation inputs. Freeze absolute and relative tolerances with the engine team before disjoint development. Reject nonfinite outputs or any |actual − reference| > atol + rtol × |reference|. Report maximum absolute error, RMS and first mismatch. Runtime tolerances remain open.

For each physical R × K matrix report B = R ceil(K/G), code bytes BG/4, scale bytes 2B and tail slots BG − RK. Charge extra physical rows and columns within those bytes once. Report byte offsets, row strides in bytes, activation strides in elements, alignment gaps, runtime maps, staging and scratch separately from offline provenance. Reconcile with [E02](layout.md). The initial E05 Q4_K and Q6_K controls require K divisible by 256 with 144 and 210 bytes per block respectively including metadata. The ternary scale test does not cover those formats. Storage alone cannot establish traffic, speed or reasoning preservation.

## Synthetic result

All five preregistered cases produced the expected verdicts at both group sizes. Each conflicting group identified the first witness pair at source coordinates 1 and G. Extra controls confirmed that signed zeros agree numerically while the first required raw scale bits survive, that literal T01 code `10` decodes to −1 and imposes a scale constraint, and that invalid codes, scales and tail padding fail source validation. The equal-scale and zero-code cases can preserve values across a group boundary even though the strict whole-block copy rejects both mappings. The intact-block case reproduces the selected source bytes.

Reproduce with `cargo test --locked -p tetanus-reference --test exact_scale`. All three tests passed in the standard debug test profile with Rust 1.101.0 on Apple M2. The checked-in fixture contains explicit values and has no seed, model revision or runtime measurements.
