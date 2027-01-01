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
