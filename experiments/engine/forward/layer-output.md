# Final normalization and full raw output

**Hypothesis.** The final RMSNorm and packed output projection can consume the active layer-27 residual rows and preserve all token and vocabulary coordinates in the pinned Qwen3 1.7B forward path. This stage is part of the eventual all-layer parity check.

Use `OutputPipelines::new(device)` and `encode_named(encoder, plan, bindings)`. The caller supplies exact named spans. F32 rows are contiguous, token-major and four-byte aligned. One token has 151,936 raw logits occupying 607,744 bytes.

| Binding | Layout |
|---|---|
| `residual` | F32 [active tokens, 2048], from layer 27 |
| `final_gain` | F32 [2048] |
| `output_weight` | Q4_K or Q6_K packed [151936 output rows, 2048 input columns] |
| `final_norm` | F32 [active tokens, 2048] |
| `logits` | F32 [active tokens, 151936] |

The projection uses the existing serial packed prompt path. The output remains full-vocabulary, unsampled and unnormalized. No token subset, softmax or head-selection rule is introduced. The caller resolves the pinned output weight, verifies its manifest and RMS epsilon, and binds the exact layer-27 and active arena views. The operator checks device identity and calls the portable span validator before dispatching either stage. It uses the caller's tracked serial encoder and does not allocate output buffers.

**Checks.** Host tests check active chunk normalization geometry and the portable validator covers malformed bindings before dispatch. Positive GPU coverage belongs to the all-layer [forward protocol](protocol.md). Before using real inputs, reject any invalid binding, wrong weight provenance or failure to compare all vocabulary coordinates against the independent CPU output. Compare final RMS separately from raw logits so errors can be localized. Run physical jobs only after a coordinator grant. No isolated hardware run, model result or acceptance tolerance is introduced here.

## Absolute position-two projection

`OutputPipelines::encode_last_named` uses the same active binding contract and
requires a three-position cache. It normalizes all active residual rows.
When the chunk contains absolute position two, it projects that normalized
row to its existing full-vocabulary destination. Earlier chunks leave all
logits untouched. The arena reservation and diagnostic all-row path are
unchanged.

The host control covers all six valid chunks at capacity three. Require
no projection for chunks before position two and exact normalized-input
and logits offsets otherwise. Stop on an invalid skipped binding accepted,
an unexpected projection, or a selected offset mismatch. A separate
integration may compare the projected row and guarded untouched rows on
device. There is no performance, memory, or numerical parity result for
this policy.

[Prior work](../../../docs/prior-art.md#e10-one-requested-vocabulary-projection--2027-01-01)
