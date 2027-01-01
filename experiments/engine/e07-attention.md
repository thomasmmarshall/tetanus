# E07 · Bounded causal attention correctness protocol

## Hypothesis and control

Streaming an online softmax can match explicit causal scores with auxiliary state independent of sequence length per query head. Use a single SIMD group per query head, reading only the visible K/V prefix. Hold the ordered Q/K/V inputs and causal position fixed. The independent Rust control materializes visible score rows in F64, subtracts the row maximum and normalizes before computing the weighted V sum. It uses exactly representable binary16 controls and does not use the Metal recurrence.

For a score $s$ and value vector $v$, update the running maximum $m' = \max(m,s)$, normalization $l' = l \exp(m-m') + \exp(s-m')$, and vector $u' = u \exp(m-m') + v\exp(s-m')$. The first key initializes the state to $(s, 1, v)$. Return $u/l$ after the last visible key. Scores use $Q \cdot K / \sqrt{D}$.

## Synthetic correctness and calibration

Start with the exact analytic control. Use a single nonzero Q channel per head, zero K and a representable constant V per head. Require elementwise equality for full prompts of lengths 1, 127, 128, 129 and 512. Change both K and V starting at token min(floor(length/2), 128) for lengths above one. Require bit-identical early outputs and a change in every subsequent output. Compare the changed whole prompt and 128-token chunks, including the final partial chunk, bit for bit. The changed values make the output sensitive to each nonzero chunk start. Check GQA, nonzero buffer offsets and query starts, and size and alias rejection.

Use a separate floating-point calibration fixture with fixed integer sequences, mixed magnitudes including near-zero inputs, large logits and dimensions 1, 31, 32, 33, 128 and 256. Include both ordinary multi-head attention and grouped query heads. Require finite outputs and report maximum absolute and RMS errors against the F64 control as unchecked, without a numerical tolerance. E04 owns model acceptance and future disjoint development comparisons. Both synthetic generators are in the Rust test source and use no external seed or model revision.

Stop the screen on causal leakage, invalid range acceptance, nonfinite output or excess numerical error. Preserve the failing case for diagnosis. Keep calibration, development comparisons and sealed model evaluation separate. This protocol specifies development correctness only.

Use `cargo test --locked -p tetanus-cli --test metal_attention -- exact_causal_and_chunked_screen --ignored --nocapture` in the default test profile after a direct physical Mac grant. Run `floating_point_calibration_screen` separately after its own grant. The build uses Metal language 2.4, disables fast math and uses explicit FMA for accumulation. The runtime reports case fingerprints as FNV-1a-64 over little-endian shape fields in declaration order and the encoded Q, K and V tensors. Exact chunks are slices of the full fixtures. Record the tested commit, toolchain and device with the output.

## Resource accounting

Q and output are dense F32, K and V dense F16. Each is ordered token, head, channel, with stride one in channels and a whole packed head vector between heads. The operator binds existing Metal buffers, dispatches one 32-lane threadgroup per query/head and allocates zero auxiliary Metal buffer or dynamic threadgroup bytes. Source-level lane-local state is at most eight query channels and eight numerator channels plus scalar state and temporaries, independent of context. This accounting excludes compiler-controlled register spills, the fixed kernel parameter block and Q/K/V/output storage. The streaming baseline still scans every visible key per query/head.

## Measurement status

No timing, footprint or model experiments in this change. A comparison over measured prompt tokens/s and stage time requires an E00 slot and matched E02/E04 control. Collect device details, flags, revisions, swap-out deltas and aggregate evidence at that gate.

## Physical exact-screen result · 2027-01-01

The exact Metal test passed on commit `09ed1ad77017e76f68f0655087aad329d0032bff`. It used the locked default test profile with Rust 1.101.0 (`4fe83d837`) and Cargo 1.101.0 (`6b5fa4792`) on an Apple M2 with 8 GPU cores, 8 GB unified memory and macOS 27.3.1 (`26C91`). Metal compiled the source at runtime with the language and floating-point options above. The pipeline enforces a 32-lane SIMD width and the fixture used four query heads, two KV heads and 128 channels per head.

| Prompt tokens | Analytic input fingerprint | First changed K/V position | Changed input fingerprint | Result |
| ---: | --- | ---: | --- | --- |
| 1 | `90a7b6c7d0112373` | — | — | Exact control passed |
| 127 | `b8d46c1765ccf393` | 63 | `8c89c772099cf393` | Exact control, causal boundary and chunk comparison passed |
| 128 | `49b8b524194a2503` | 64 | `4a6bcee24bba2503` | Exact control, causal boundary and chunk comparison passed |
| 129 | `651bd0cda085eb73` | 64 | `9e3d7cb7cc6a2b73` | Exact control, causal boundary and chunk comparison passed |
| 512 | `25ba75e406a95ca3` | 128 | `b15b3437efc95ca3` | Exact control, causal boundary and chunk comparison passed |

All 459,264 analytic control outputs were exact. For the changed fixtures, all 163,328 outputs before the perturbation were bit-identical to their analytic outputs. Each of the 295,424 outputs at or after the perturbation changed in the expected direction, and all 458,752 outputs matched their whole-prompt counterparts bit for bit when run in chunks. The screen also rejected misaligned, short, overflowing and aliased output ranges. The 129-token case included a final chunk of one token.

The floating-point calibration screen remains pending, including its other head dimensions and the independent F64 score comparison. No model, performance or energy runs were made.
