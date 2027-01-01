# Packed projection sensitivity

Use the existing Metal stream and small dispatch controls and packed tile
designs (see [prior work](../../../docs/prior-art.md)). Hypothesis: if
packed streaming dominates, reducing the unique weight footprint to one
row per dispatch should substantially reduce GPU time. Compare the
unmodified packed kernel with stride zero, a contiguous XOR scan of each
stored weight byte once and the original pipeline dispatching one output
row. Keep dispatch count and bindings. Scan omits activation reads and
arithmetic and does not repeat across token tiles. One row of output
still performs work. Neither control isolates an exact time fraction.

Use synthetic Q4_K gate, Q6_K down and Q6_K vocabulary shapes at commit
5cb0beb. On M2 run the Objective-C++ harness directly against the shipped
Metal source so command buffers can vary without touching inference.
Use one warmup and five shuffled rounds per case, MT19937 seed 17.
Report median GPU duration per dispatch. Reject command, data probe or
timestamp failures, missing rows and v2 correctness monitor stops (60 s).
No generation, model data, or comparisons of model quality.

```sh
clang++ -O3 -std=c++17 -fobjc-arc -framework Metal -framework Foundation experiments/engine/cli-pair/projection.mm -o runs/projection
runs/projection
```

## Hot-row arithmetic control

Compare hot packed rows with pre-expanded synthetic hot FP32 rows under the
same dispatch geometry, activation loads, lane order and reductions.
Replace only the lane unpack branch. The input values differ. A faster
expanded arm suggests unpack or its load and register cost matters. This
changes cache footprint, load type and compiler scheduling too. It is
not a dense model benchmark. Same seed, rounds, monitor and failure rules.

## Results on 1 January 2027

Apple M2 8 GB, macOS 27.3.1, battery. No additional system swap-outs in
either run. See [projection samples](projection.csv) and [hot samples](hot.csv).
Reproduce the second source with `python3 experiments/engine/cli-pair/hot.py > runs/hot.mm`
and use the same compiler options. Median milliseconds per dispatch follow.
The last two columns are a separate randomized experiment.

| Matrix | Tokens | Full | Single weight row | Scan | One output row | Hot packed | Hot FP32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gate Q4_K | 16 | 1.49409 | 1.46562 | 0.07875 | 0.00783 | 1.47157 | 1.69728 |
| Down Q6_K | 16 | 1.58146 | 1.54583 | 0.11409 | 0.01988 | 1.54846 | 1.74809 |
| Gate Q4_K | 1 | 0.22206 | 0.22081 | 0.07865 | 0.00504 | 0.22140 | 0.08418 |
| Down Q6_K | 1 | 0.23499 | 0.17371 | 0.11340 | 0.01283 | 0.17394 | 0.14941 |
| Head Q6_K | 1 | 5.35379 | 4.22504 | 2.69225 | 0.00713 | 4.22500 | 1.99258 |

One weight row improved 16-token gate and down times by only 1.9% and
2.3%. Pre-expansion was slower. Prioritize sharing activation loads across
output rows and increasing dot-product throughput with a packed matrix
tile. These probes cannot distinguish arithmetic stalls from activation
traffic or occupancy. A one-row dispatch costs at most 1.3% of the full
prompt dispatch here, making host launch tuning a lower priority.

At one token the Q4_K hot FP32 control took 62% less time than hot packed.
Test vectorized partial dot products that apply group scales after accumulation
with separate numerical checks. The Q6_K head benefits from both weight reuse
and cheaper unpack. Its full dispatch alone took 5.35 ms on synthetic data.
Avoid expanding the entire model based on hot-row results. Measure a real
end-to-end replay before claiming gains. Five rounds are descriptive.
