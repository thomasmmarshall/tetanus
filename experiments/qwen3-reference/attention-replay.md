# Offline replay of the pinned three-token attention trace

**Hypothesis.** Differences in the retained F16 value cache explain most
of the cross-backend attention difference at positions 1 and 2. This is a
retrospective diagnostic on the existing [calibration capture](joined-sequence.md)
of block 0 for [0,42,42], with no RNG, new input, inference or device work.
The receipt records the capture commit, model revision and hash, build
flags, binary hash, hardware, OS and memory observations. It also pins
the private trace digest. [Capture receipt](sequence-aggregates.json)

Check the digest, trace schema, finiteness, same-source K/V rounding
and bitwise partition agreement before reporting any aggregate. Stop on
the first input error. Use [3] as the reference schedule after confirming
[1,1,1], [1,2] and [2,1] match within each backend, including signed zeros.
The replay tests plant changed values, changed scores, a native arithmetic
residual and signed-zero partition drift. At position zero the replay
uses one weight of one, so the observed difference should agree exactly
with the stored value difference.

For each position and query head, replay causal softmax in F64 using the
retained rotated F32 query and widened F16 key slots from the head's
contiguous GQA group. Use max-subtracted softmax with scale 1/sqrt(128).
For stacked cache values V and replay weights w, let bars denote the
mean across backends and let Δ denote Metal minus CPU.

- Stored V contribution is mean(w) · ΔV.
- Stored Q/K contribution is Δw · mean(V).
- Native arithmetic difference is Δcaptured_attention − Δ(w · V).

The first two terms sum to the replay difference up to F64 rounding.
The symmetric split averages the two orders in which one can change
the weights and values. Report max absolute and RMS over 2,048 output
coordinates per position. These norms are computed independently, so
they need not add.

    python3 -B experiments/qwen3-reference/attention_replay.py \
      "$private_trace" experiments/qwen3-reference/sequence-aggregates.json

## Results · 2027-01-01

The digest and all four partitions passed validation. Each entry below
shows max absolute / RMS. The aggregate JSON also records each backend's
native-minus-replay error, maximum derived weight difference and unequal
F16 cache bit counts. [Aggregate JSON](attention-replay-aggregates.json)

| Position | Observed | Stored V | Stored Q/K | Native arithmetic difference | Observed minus stored V |
|---|---:|---:|---:|---:|---:|
| 0 | 6.10352e-5 / 1.92219e-6 | 6.10352e-5 / 1.92219e-6 | 0 / 0 | 0 / 0 | 0 / 0 |
| 1 | 1.15603e-4 / 3.53024e-6 | 1.15507e-4 / 3.52799e-6 | 5.54918e-7 / 5.29490e-8 | 9.52824e-7 / 7.51081e-8 | 1.01328e-6 / 8.89091e-8 |
| 2 | 1.21325e-4 / 3.92617e-6 | 1.21347e-4 / 3.92657e-6 | 3.31182e-7 / 2.93218e-8 | 2.71577e-7 / 2.97351e-8 | 2.60770e-7 / 2.99482e-8 |

Stored V accounts for the entire position-zero difference and dominates
at positions 1 and 2. The V term captures changed F16 contents, which
combine upstream value projection differences with cache rounding.
Same-source rounding passed for both backends. The largest F64 replay
weight changes are 1.92205e-6 at position 1 and 3.57372e-6 at position 2.

CPU uses ordered score FMAs and scales by dividing by sqrt(head width),
then accumulates normalized value weights. Metal uses lane-strided FMAs
with a SIMD score reduction, reciprocal-sqrt multiplication and online
softmax with fused numerator updates. The capture contains no native
scores, softmax weights or partial accumulators. The aggregate native
arithmetic term therefore cannot isolate any of these stages. F64 replay
holds the captured inputs fixed and provides no independent model
oracle. Cross-backend numerical parity remains **Unchecked**.
