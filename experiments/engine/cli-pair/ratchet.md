# Sequential native replay gates

For each isolated change, compare the candidate with the immediately
preceding merged release using the [battery protocol](../cli-pair.md).
Use two Tetanus executables. In the battery runner change the llama label
to base throughout and pass `replay` instead of a model path as its first
argument. No other runner changes. On the physical 8 GB M2 use the pinned
Qwen3 1.7B, same release flags, context 1024, 16 prompt IDs, 15 forced
steps, 12 fresh pairs of processes, random order, excluded warmups and
one cumulative v2 monitor. Stop on the existing safety or validation
conditions. Require all 192 paired selections to agree. Use primary total
base/candidate ratio above 1 with two-sided sign p < .05, and lower median
target-stage time. These are individual development gates without a family
error correction. Stop the sequence if a stage cannot pass. No inference
about conversation quality or new head-to-head llama.cpp speed.

## 1. Q4_K paired decode

Hypothesis: compute two rows per SIMD group to reuse activation loads
and the input sum for minimum correction. Retain the previous scalar
path for odd row counts and unsupported SIMD widths. Target decode.
Check paired and odd synthetic fixtures against the independent scalar
reference before timing.

[All pairs](gate1.csv) on macOS-27.3.1-arm64-arm-64bit-Mach-O, battery. Baseline commit
`d4505c838b049e3f102a29a243a9d97d81e10742`. Tested candidate tree `274f6b0b76f887ecaa5cc07cf20fb23a063157e0`
before adding results. Release hashes (base then candidate) were
`296a75cb9ae7f156a2b38b185b322d2577aa59e5ee98a6c993698cd5006dd072` and `8c3048a27f2497313593232b163b353e58d21d001a46dc5709d143b96cdfe903`.

| Build | Median prompt ms | Median 15-step decode ms | Median total ms | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| base | 148.209 | 475.181 | 622.819 | 31.57 |
| tetanus | 147.588 | 436.137 | 583.351 | 34.39 |

Candidate won 12/12. Median paired base/candidate latency ratio
1.07130, 96.14% interval [1.03150, 1.07421],
two-sided sign p = 0.00048828. 192/192 winners agreed. System swap-out
increase across the job was 0 bytes. Only this short workload is covered.

## 2. SIMD-group prompt multiplication

Target prompt latency. For native 16- or 32-token chunks, stage one
packed block from eight output rows and multiply two 8×8 activation
fragments per inner step. Retain F32 operands and accumulators. Require
exact independent dyadic fixture controls including 16 and 32 tokens.
Reassociation may change other scores. Apply the same paired gate.

The 1,024-position run stopped on sustained warning pressure during
pair 3 with 206,307,328 bytes of additional system swap-outs. Complete
base/candidate prompt and decode ns, in order, were
148313000/99510833 and 454985292/445791500 (base first), then
147214834/106463791 and 439491166/494230875 (candidate first). No decision.

For steps 2–4 use a separate 64-position regime on both binaries, enough
for the full 31 positions. The smaller KV reservation reduces exposure to
host pressure. Change only the runner context argument from 1024 to 64.
One attempt per candidate, same cumulative v2 monitor and previous
decision criteria. No pooling across contexts or direct llama.cpp claim.

[All pairs](gate2.csv) on macOS-27.3.1-arm64-arm-64bit-Mach-O, battery. Baseline commit
`53b697a52e691f0e2100abbd3e11a8e19c63cd4a`. Tested candidate tree `589000e91e40f34e8b23600ff1fb016fce29446f`
before adding results. Release hashes (base then candidate) were
`8c3048a27f2497313593232b163b353e58d21d001a46dc5709d143b96cdfe903` and `d4a18dd5472f2ac7c9d496419de503d56547235fc0aa52abfc7675b3a8bc880c`.

| Build | Median prompt ms | Median 15-step decode ms | Median total ms | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| base | 147.119 | 434.771 | 581.884 | 34.50 |
| tetanus | 99.519 | 436.718 | 536.163 | 34.35 |

Candidate won 12/12. Median paired base/candidate latency ratio
1.08821, 96.14% interval [1.08041, 1.09491],
two-sided sign p = 0.00048828. 192/192 winners agreed. System swap-out
increase across the job was 0 bytes. Only this short workload is covered.

## 3. Q6_K vocabulary head

Hypothesis: narrower integer unpack or more rows per SIMD group reduce
register traffic and amortize activations. Compare the merged two-row
kernel with narrow (16-bit intermediate codes), four-row and four-row
narrow versions on the same synthetic head. Require identical output bits.
Use the projection harness, one warmup and nine shuffled rounds per
variant. Stop on invalid output, failed command or v2 correctness stop.
Advance only a faster variant by median GPU duration to the same
64-position gate, targeting decode. If no candidate beats the incumbent,
retain the existing head. Do not change the block projections.

[Head samples](heads.csv) from [generator](heads.py), run in repo root
with an empty runs directory and compile runs/h.mm as in projection.md.
Variants 0–3 took median 3.848, 3.713, 3.681 and 3.720 ms respectively
(old, narrow, four rows, four narrow). All 151,936 synthetic outputs
matched bitwise every time. No additional swap-outs. Test variant 2.

[All pairs](gate3.csv) on macOS-27.3.1-arm64-arm-64bit-Mach-O, battery. Baseline commit
`8a87d59ad5e146e371ca15fc0cec843e301da292`. Tested candidate tree `c87e6a656a3032d8603dae78e91a62cabe9ad702`
before adding results. Release hashes (base then candidate) were
`d4a18dd5472f2ac7c9d496419de503d56547235fc0aa52abfc7675b3a8bc880c` and `fb43a215b1ac47a780ef9c643dfa9b1449c4f973bd26d9d13778e5bcd1bbe446`.

| Build | Median prompt ms | Median 15-step decode ms | Median total ms | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| base | 99.565 | 433.352 | 533.468 | 34.61 |
| tetanus | 99.465 | 430.860 | 530.383 | 34.81 |

Candidate won 10/12. Median paired base/candidate latency ratio
1.00396, 96.14% interval [1.00109, 1.00887],
two-sided sign p = 0.03857422. 192/192 winners agreed. System swap-out
increase across the job was 0 bytes. Only this short workload is covered.

## 4. Gate and up fusion

For a single token, evaluate both Q4_K matrices with shared activations
and correction sums. Apply the original split-exponential SwiGLU directly
to their reduced values. Expect lower decode time from fewer dispatches
and intermediate writes. Keep all other formats, prompt chunks and tapped
reference paths unchanged. Check against separate projections plus
SwiGLU on device before the same 64-position gate.

[All pairs](gate4.csv) on macOS-27.3.1-arm64-arm-64bit-Mach-O, battery. Baseline commit
`5e5b3e51ea577f465459aebe029b4e0780c32f3d`. Tested candidate tree `9085179c540615a38b33bb7860092b78935bf967`
before adding results. Release hashes (base then candidate) were
`fb43a215b1ac47a780ef9c643dfa9b1449c4f973bd26d9d13778e5bcd1bbe446` and `ac8d95faf678e1786448b82c85e84071c651742aeece9d85682950901eaae920`.

| Build | Median prompt ms | Median 15-step decode ms | Median total ms | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| base | 100.309 | 433.847 | 534.340 | 34.57 |
| tetanus | 99.985 | 431.064 | 530.939 | 34.80 |

Candidate won 9/12. Median paired base/candidate latency ratio
1.00639, 96.14% interval [0.99502, 1.05080],
two-sided sign p = 0.14599609. 192/192 winners agreed. System swap-out
increase across the job was 0 bytes. Only this short workload is covered.

**Decision.** Reject for production. The interval includes parity.
The independent Metal check matched the separate gate and up projections
and SwiGLU. The end-to-end evidence did not clear the latency gate.
Apply [fusion.patch](fusion.patch) to 5e5b3e5 to reproduce the candidate,
then run the ignored packed prompt tests including fused_gate_matches_separate_projections.
Keep the step 3 binary as the control for any subsequent work.

## 5. Load-time weight interleave

Start with the fixed vocabulary head. Transform four consecutive packed
rows in place to interleave equal-offset bytes. Hypothesis: contiguous
four-byte reads improve GPU throughput. Keep every weight bit, scale and
accumulation order unchanged. No changes to on-disk GGUF. Use the step 3
synthetic harness and same nine shuffled rounds with the current head as
control. Require identical finite output across all 151,936 IDs and lower
median GPU time before testing the CLI. Count one-time host transform
cost and scratch bytes separately. Use the same 64-position gate for the
resident session. Retain the current release if either check fails.

The [initial interleave](interleave.csv) lost all nine rounds, median
12.196 ms vs 10.900 ms, 41.118 ms one-time in-place C++ transform,
zero swap increase. Absolute times also changed sharply from step 3.
Compare only within the same test. Reject byte interleaving. A second
candidate keeps the four original row calculations and aligns each
192-byte code payload by separating the 16 scale bytes and two
multiplier bytes. Identical controls, timing and selection rule.

The [aligned layout](planes.csv) lost eight of nine rounds, 6.658 ms vs
6.036 ms median, 19.532 ms transform and zero swap increase. The original
runtime varied substantially between screens. No claim about the cause.
Both experiments reproduced all 151,936 synthetic scores bit for bit.
Neither qualified for CLI integration. The original model is unchanged.

**Reproduction.** At 40a21dd plus these experiment files, use the
[driver](repack.mm) with the same M2, RNG seed 17, Metal 2.4 and Clang
flags as [projection.md](projection.md). In an empty local runs directory
copy repack.mm to runs/ip.mm. Concatenate the CLI head.metal with
[interleave.metal](interleave.metal), renaming their respective entry
points from head_q6k and head_interleaved to head_0 and head_1, to make
runs/mergedheads. For the second experiment apply [planes.patch](planes.patch)
to runs/ip.mm and generate runs/alignedheads using [planes.metal](planes.metal)
as the second shader, renaming its head_q6k to head_1. Variant 0 is
always the shipping layout. The comparison harness retains a second
255,252,480-byte buffer to keep the control available. The transformation
itself uses a 6,720-byte temporary per four rows reused across groups.
Startup cost here measures that in-place transform only, excluding
the harness copy and any model loading. No physical savings established.
