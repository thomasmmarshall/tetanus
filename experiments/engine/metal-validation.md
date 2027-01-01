# E05 and E07 · Metal operator contract

[Register](tasks.md) · [Shared protocol](protocol.md) · [Comparison helper](../../crates/tetanus-cli/tests/support/metal_error.rs)

Proposed interfaces for synthetic fixtures. A passing primitive alone cannot establish E10 parity. Confirm real bindings against E02 and E06 and work counts against E01 before model use.

| Operation | Inputs and output | Initial dispatch and control |
|---|---|---|
| Decode | W[N,K] in native Q4_K or Q6_K blocks of 256, row stride in bytes. Contiguous F32 x[K] and y[N]. | One SIMD group per row. Check exact packed codes and lossless round trips against independent values before comparing y with materialised rows. |
| Prompt control | F32 X[T,K], W[N,K], Y[T,N] with row strides in elements. | Compare 16 by 16 tiles against repeated scalar rows for Y = X Wᵀ. Two F32 tiles use 2 KiB per threadgroup. Charge any conversion separately. |
| Causal attention | Contiguous token, head, channel order. F32 queries and outputs, F16 keys and values, D from 1 to 256. | Compare bounded accumulation with explicit scores. Query i sees keys 0 through query_start + i inclusive. Query head h maps to floor(h / (Hq / Hkv)). |

Require positive dimensions, integral grouping and enough valid KV positions for every query. Validate byte offsets, alignment, nonoverlap of writes with reads, checked last addresses and shader index arithmetic before encoding. Check each pipeline's execution width and threadgroup limits. Mask tile tails while keeping all threads required by barriers active. Reject unsupported layouts explicitly.

The caller owns submission. Retain buffers, constants and staging through the last pending access, including cancellation. E08 reuse starts strictly after max(last_use, gpu_through). Require successful completion before host reads. Plan for zero global intermediate bytes in these candidate kernels. Count output, persistent KV, staging and any materialised controls separately. Dense prompt weights alone cost 4NK bytes without padding. Avoid expanding an entire checkpoint.

## Numerical procedure

Hypothesis: each implementation reproduces an independent scalar evaluation of its stored inputs within a bound frozen for that operator and precision. Use actual rounded F16 values. Accumulate references in F64. Keep E04 trace names such as `000.q_rope`, `000.k_rope` and `000.attention` at corresponding integration boundaries.

1. Start with exact synthetic controls. Include cancellation, zero, mixed signs, isolated lanes and padding sentinels. Require exact agreement only where representability and intermediate arithmetic justify it. Check causal independence by changing future values. Reject missing writes, invalid bindings accepted, device errors or any mismatch.
2. For calibration, propose seed 17 with signed mixed magnitudes and near-zero outputs. Separate Q4_K, Q6_K, dense F32 and mixed attention. Cover single and multiple blocks, partial tiles, GQA and nonzero query starts. Register the exact generator, shapes, compiler options and commands with the numerical owner before release. No calibration grant or general bounds exist yet.
3. For each logical output in trace order let e = |candidate − reference|. Report count, max e, RMS = sqrt(sum(e²)/count) and first failing index per case. Calibration without bounds returns Unchecked. After E04 freezes finite nonnegative bounds require e ≤ atol + rtol × |reference| at every index. Stop on nonfinite values or the first failed case. Keep raw traces local.
4. Reserve distinct fixtures for development (proposed seed 29). Include prompt lengths 1, 127, 128, 129 and 512 with tail chunks and changed positions. Verify disjoint inputs before release. Never refit on development or sealed examples. Defer timing to E00 and the physical queue.

Run `cargo test --locked -p tetanus-cli --test metal_validation` for host-only checks of the comparison rule. For RMS, divide errors by the largest absolute error before squaring and restore the scale after the square root. Return zero when all errors are zero. This avoids overflowing or losing the entire sum for extreme finite references. These tests exercise invented arrays without loading models or invoking Metal.
