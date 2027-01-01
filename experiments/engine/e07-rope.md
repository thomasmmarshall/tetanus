# E07 · Qwen3 rotary embedding and KV cache writes

This primitive joins normalized Q/K and projected V to bounded causal attention for Qwen3 1.7B. The [reference protocol](../qwen3-reference/protocol.md) defines the convention. The initial geometry is 16 query heads, eight KV heads, 128 channels per head, full rotary width, and theta 1,000,000. A plan covers consecutive absolute positions in one layer, from `position_start` inclusive to `position_start + tokens` exclusive, within a caller-provided cache capacity at most 40,960.

For absolute position $p$, pair channel $i$ with $i+64$ and use angle $p\theta^{-2i/128}$. Rotate Q and K as $(x\cos(a)-y\sin(a),x\sin(a)+y\cos(a))$. Store Q in F32 and store rotated K and unrotated V in F16. Both cache tensors keep eight physical heads. The attention consumer maps each contiguous group of two query heads to one KV head.

## Buffer and completion contract

Each buffer is dense token/head/channel order. The F32 inputs `q_norm`, `k_norm` and projected V, and the F32 output `q_rope`, describe only the chunk. The F16 key and value bindings start at position zero and span their entire declared capacity. Cache writes target only the absolute chunk positions. Offsets are four-byte aligned. The encoder validates binding bounds and disjoint output spans, including within a shared Metal arena. The runtime allocates distinct staging ranges and owns submission, hazards, cache validity and publication of committed depth. No dispatch allocates or grows cache storage.

The kernel uses one thread per rotary pair across the Q and KV heads. Metal language 2.4 is pinned and fast math is disabled. Source-level scratch is limited to thread-local temporary values and fixed copied parameters. The dispatch exposes no F32 `k_rope` buffer before F16 rounding. In traces, use `k_cache_f16` for the stored values and distinguish error versus the unrounded F64 `k_rope` oracle from error versus its independently F16-rounded output.

## Synthetic controls

The host fixture uses token IDs `[0]` and `[0, 42, 42]` to generate invented projection rows. For each flat row coordinate $i$, the scalar is $((11i+\lfloor i/7\rfloor+3\,\mathrm{id}+s)\bmod 35-17)/16$, with offsets $s$ equal to 5 for Q, 9 for K and 23 for V. There is no seed, model or reserved evaluation data in this fixture. The F64 oracle uses a channel-indexed rotate-half formulation and independent binary16 rounding. Host checks verify exact position-zero output, detect an omitted absolute start, adjacent instead of split-half pairing and incorrect rotation of V, and verify paired binary16 tie cases and bounded write ranges.

The opt-in Metal screen uses five cache slots. It first writes absolute position zero alone and checks exact Q and rounded K/V plus intact sentinels. It then writes positions 1 and 2 to the existing cache and compares with a fresh full write bit for bit. The screen verifies that the earlier cache entry and unused tail stay intact, and that short or aliased bindings are rejected. Stop on an exact control failure, incomplete or nonfinite data, a binding failure or a Metal error. For general nonzero positions, report count, max absolute error with its first index and RMS versus the F64 and stored-precision controls as Unchecked. E04 owns numerical acceptance.

Use `cargo test --locked -p tetanus-cli --test metal_rope` for the host controls. The opt-in screen command is `cargo test --locked -p tetanus-cli --test metal_rope -- physical::qwen3_rope_and_cache_screen --exact --ignored --nocapture`, subject to an exclusive physical slot. The host tests passed. The model pass and performance evaluation are pending.

## Physical synthetic result · 2027-01-01

The exclusive physical M2 screen passed on `45fd92edf0173f9babb498c41f152007c638a3ce` with 8 GPU cores, 8 GB unified memory, macOS 27.3.1 (`26C91`), Rust 1.101.0 and Cargo 1.101.0. It used the locked default test profile, the MSL options above, and only the invented projection rows. Position zero was exact. The full and cached chunked forms of `[0, 42, 42]` produced bit-identical Q, K and V outputs. The earlier cache entry and two later unused slots remained intact. The invalid output alias and short cache controls were rejected.

| Comparison | Count | Max absolute error | First max index | RMS error | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| `q_rope` F32 versus F64 | 6,144 | 1.360700546e-7 | 4546 | 1.823486467e-8 | Unchecked |
| `k_cache_f16` versus unrounded F64 `k_rope` | 3,072 | 4.635069475e-4 | 1037 | 8.366371871e-5 | Unchecked |
| `k_cache_f16` versus independently rounded F16 | 3,072 | 0 | 0 | 0 | Unchecked |

Indices are zero-based in token/head/channel order. The stored-precision K comparison had zero error on this fixture. The unrounded comparison includes F16 storage rounding. Model integration and numerical acceptance remain open. The screen did not collect inference or performance measurements.
