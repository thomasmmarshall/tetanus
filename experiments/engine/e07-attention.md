# E07 · Bounded causal attention correctness protocol

## Hypothesis and control

Streaming an online softmax can match explicit causal scores with auxiliary state independent of sequence length per query head. Use a single SIMD group per query head, reading only the visible K/V prefix. Hold the ordered Q/K/V inputs and causal position fixed. The independent Rust control materializes visible score rows in F64, subtracts the row maximum and normalizes before computing the weighted V sum. It uses exactly representable binary16 controls and does not use the Metal recurrence.

For a score $s$ and value vector $v$, update the running maximum $m' = \max(m,s)$, normalization $l' = l \exp(m-m') + \exp(s-m')$, and vector $u' = u \exp(m-m') + v\exp(s-m')$. The first key initializes the state to $(s, 1, v)$. Return $u/l$ after the last visible key. Scores use $Q \cdot K / \sqrt{D}$.

## Synthetic correctness and calibration

Start with the exact analytic control. Use a single nonzero Q channel per head, zero K and a representable constant V per head. Require elementwise equality for full prompts of lengths 1, 127, 128, 129 and 512. Change both K and V starting at token min(floor(length/2), 128) for lengths above one. Require bit-identical early outputs and a change in every subsequent output. Compare the changed whole prompt and 128-token chunks, including the final partial chunk, bit for bit. The changed values make the output sensitive to each nonzero chunk start. Check GQA, nonzero buffer offsets and query starts, and size and alias rejection.

Use separate floating-point calibration cases with mixed magnitudes and a near-zero output control. Compare against the explicit F64 oracle over the decoded stored F16 values. Report the element count, maximum absolute error with its first flat index, RMS error and input fingerprint per case as Unchecked. Stop on nonfinite or missing values, invalid binding acceptance or Metal execution failure. E04 owns model acceptance and disjoint development comparisons. Seed 29 is reserved for development and unused here. No model is used.

- **Mixed magnitude cases.** Use $D$ in {1, 31, 32, 33, 128, 256}, four queries at positions 125–128 over 129 KV tokens and four query heads. Use four KV heads at $D=31$ and two at other dimensions. Index every flattened tensor independently from zero. Let $L$ have entries −2, −1, −1/2, −1/4, 0, 1/4, 1/2, 1, 2. Q uses $L[(5i+\lfloor i/7\rfloor) \bmod 9]$ scaled by 64 when $i$ is divisible by 3 and by 1/64 otherwise. K uses $L[(7i+\lfloor i/5\rfloor+1) \bmod 9]$. V uses $L[(4i+\lfloor i/11\rfloor+2) \bmod 9]$.
- **Near-zero control.** Use $D=33$, four query heads, two KV heads, one query at absolute position 4 and six KV positions. Positions (0, 1) share identical signed unit keys and positions (2, 3) share identical signed magnitude-two keys. Initialize a 32-bit state to 17. Advance it by $x \gets (1664525x+1013904223) \bmod 2^{32}$ and use bit 31 for the sign on each element of Q (magnitude 1/64), K at position 0, K at position 2, V at position 0, and V at position 2, in that order. K positions 4 and 5 are zero. Set V at position 1 to the opposite sign of V at position 0 with magnitude $1-2^{-11}$. Set V at position 3 to the exact opposite of V at position 2. Set V at position 4 to zero and at future position 5 to 16. The nonzero paired residual is exactly $\pm 2^{-11}$ after F16 storage. The F64 reference at each channel should have absolute value in $[2^{-14},2^{-12})$, verified by the host fixture test as a property of the oracle. The near-zero input fingerprint is `8c7f15760befa22d`.

Stop the exact screen on causal leakage, invalid range acceptance, nonfinite output or any exact mismatch. Preserve the failing case for diagnosis. Keep synthetic calibration, development comparisons and sealed model evaluation separate.

Use `cargo test --locked -p tetanus-cli --test metal_attention -- exact_causal_and_chunked_screen --ignored --nocapture` in the default test profile after a direct physical Mac grant. Run `cargo test --locked -p tetanus-cli --test metal_attention -- physical::floating_point_calibration_screen --exact --ignored --nocapture` separately after its own grant. The build uses Metal language 2.4, disables fast math and uses explicit FMA for accumulation. The runtime reports case fingerprints as FNV-1a-64 over little-endian shape fields in declaration order and the encoded Q, K and V tensors. Exact chunks are slices of the full fixtures. Record the tested commit, toolchain and device with the output.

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

The exact screen used no model and collected no performance or energy evidence.


## Physical floating-point calibration · 2027-01-01

The predeclared Metal calibration test ran on commit `330bdf716838ceed6dae45fbacb2ad9c66afa7b9` and completed all seven cases. The device was an Apple M2 with 8 GPU cores and 8 GB unified memory on macOS 27.3.1 (`26C91`). The locked default test profile used Rust 1.101.0 and Cargo 1.101.0. The shader was compiled at runtime with the MSL options specified above. All 7,828 outputs were finite. The maximum-error index is zero-based in token/head/channel order.

| Case | D | Input fingerprint | Count | Max absolute error | First max index | RMS error | Verdict |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| mixed | 1 | `ae6bcbeb5f4432d8` | 16 | 1.156199425e-08 | 10 | 3.683526792e-09 | Unchecked |
| mixed | 31 | `fd1655c5e53d543c` | 496 | 3.438751783e-09 | 475 | 1.485293385e-09 | Unchecked |
| mixed | 32 | `9624644041e01ca1` | 512 | 2.292536452e-09 | 199 | 8.888890656e-10 | Unchecked |
| mixed | 33 | `c359f93d90bc79b7` | 528 | 1.110223025e-15 | 169 | 4.168274747e-16 | Unchecked |
| mixed | 128 | `1bf432273b8e8403` | 2048 | 5.542225559e-08 | 1155 | 9.984095982e-09 | Unchecked |
| mixed | 256 | `8e1cb1bedf062810` | 4096 | 5.735267206e-08 | 1539 | 1.505549185e-08 | Unchecked |
| near-zero | 33 | `8c7f15760befa22d` | 132 | 1.776092817e-08 | 99 | 6.436134940e-09 | Unchecked |

The near-zero F64 fixture guard succeeded on all 132 outputs. E04 retains ownership of any tolerance and disjoint development check. This calibration used no model and reports no timing, peak footprint or energy evidence.

## Portable tests of the exact validator · 2027-01-01

The exact Metal screen and portable tests share the input fixture and output checks. A host test verifies all nine fingerprints from the exact physical screen. Run `cargo test --locked -p tetanus-cli --test metal_attention` for the portable controls.

| Planted output failure | Portable control | Required rejection |
| --- | --- | --- |
| A final chunk omits its absolute query start | Compute the tail with the independent F64 explicit-score oracle at positions 128 and 0 on the same 129-token fixture | The reset tail differs at its first element |
| A query reads one future key | Replace the output at the boundary immediately before the changed KV prefix with the valid output one token later. The two queries are identical | The prefix bit check identifies the first changed element |
| The perturbation has no effect | Substitute the original whole output for the changed output | The first output at the boundary must increase |
| Grouping uses interleaved KV heads | Permute the analytically known contiguous head outputs to interleaved order | The first channel of the second query head differs |
| An output is missing or nonfinite | Truncate the output or plant infinity or the NaN bit pattern used to prefill the Metal output | Reject the length or report the index of the nonfinite element |

These use the previously published synthetic exact inputs. No seed, reserved development or sealed data, floating-point tolerance, or GPU run enters this host screen.
