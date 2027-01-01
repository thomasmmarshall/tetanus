# Research forward passes

## First executable slice

Hypothesis: a scalar F32 SwiGLU block can stream valid intermediate activations in prompt order and reproduce the masked and compact projections of the independent F64 reference on a synthetic fixture. Run `cargo test --locked -p tetanus-engine`. No model, Metal, randomness or timing is involved.

The [session](../../../crates/tetanus-engine/src/lib.rs) binds immutable row-major weights and reuses one intermediate row and one output row. For each valid input x compute z = SiLU(gate x) ⊙ (up x). Apply the optional mask to the down projection only. The callback borrows z and the output with layer, prompt and within-prompt position. Padding follows valid rows and receives no callback. The caller must discard partial case results on failure. Do not store full model traces to calculate channel summaries.

The [test](../../../crates/tetanus-engine/tests/research.rs) uses five inputs, four intermediate coordinates and five outputs with the final output zero. Each gate reads the first input, always 1. Up reads the remaining four inputs. Down has diagonal (6,5,2,1). Use both signs of each tail. The calibration tail (1,−2,5,−6) gives mean absolute products SiLU(1) × (1,2,5,6). The magnitude mask keeps coordinates 0 and 1. The activation mask keeps 2 and 3. Compare physical slices to masking exactly and F32 values to the separate F64 implementation with absolute tolerance 1e−6 plus 2e−6 times the reference magnitude. These bounds apply only to this toy case. Stop on the first failed assertion.

| Tail | Magnitude SSE / SiLU(1)² | Activation SSE / SiLU(1)² |
| --- | ---: | ---: |
| (1,1,−7,−8) | 520 | 122 |
| (7,−8,1,−1) | 10 | 6728 |

SSE sums squared output differences from intact over both rows and all outputs. The negative-gate and subnormal-gate stress tests use a separate relative error limit of 1e−6 with no absolute floor. When the gate magnitude is below twice the smallest positive normal F32 value, sigmoid rounds to one half. The implementation widens that product before rounding the final activation to F32. The reversal under shift prevents a general preference for one mask. The fixture does not test a language model.

## Token milestone and comparison plan

Start with the [registered calibration](../../qwen3-reference/protocol.md) prefix [0] at absolute position 0 in a fresh Qwen3 1.7B session. Then check [0,42,42] at positions 0 through 2. No template, BOS insertion, padding, sampling or implicit KV reuse. Require all 151,936 raw logits at each requested position. Compare block 0, 13 and 27 residuals and final RMS output to the independent oracle. Localize discrepancies with Q/K normalization, RoPE and attention taps. Distinguish F32 pre-cache values from stored F16 K/V. Freeze numerical gates by stage and precision before development. No GGUF-backed engine forward pass is implemented here.

Compare matched llama.cpp and engine cases with the same model revision, IDs, positions, requested rows, synchronization and validation. Report cold and warm cases separately. Begin cold wall time before verification, loading and session setup. End after synchronized output checks and teardown. For a warm series charge setup once across the registered case count and report setup separately. Primary metric is total wall time including failed work divided by validated cases. If none validate, report failure without a ratio. Report throughput separately under [E01](../e01/protocol.md), peak physical footprint, pressure and both startup and per-request swap deltas including warmups. Keep raw logits local. Apply [E00](../e00/protocol.md) before timing. Stop on the first invalid case, fallback, missing telemetry, critical pressure or thermal warning. This plan needs a frozen runner, matched validation workload and queue grant before execution.

Only omit a logit row if it is unused. Selected vocabulary entries may be compared against gathered full outputs for raw-score queries. Normalized scoring requires the full denominator and generation requires full logits. Teacher-force all suffix pieces including the terminator. Compare independent batch rows against singleton cases. Test prefix sharing only with identical model, settings, token IDs and positions, explicit cache ownership and cold replay checks for every sibling. Activation scoring consumes every valid row even when logits are omitted. Keep calibration, development and sealed tasks separate.
