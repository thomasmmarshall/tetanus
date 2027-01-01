# Short forced CLI replay · registration 2027-01-01

This separately requested timing comparison asks whether the median within-pair
latency ratio differs from one on the coordinator's AC-powered Apple M2 8 GB.
[E00](e00/results.md) failed pp512 drift calibration and stays blocked.
This narrow comparison cannot establish general latency readiness, energy,
conversation quality, or removal of thermal, order and cache effects.

Use the same local qwen3-1.7b.gguf from baseline-models.lock (ggml-org
Q4_K_M daeb8e2d528a760970442092f6bf1e55c3b659eb). Verify SHA-256 before
timing and hold the source unchanged. Freeze the reviewed Git revision,
OS/build, model pin, native release build (cargo build --release --locked),
llama.cpp revision and compiler/link flags, binary digests and AC state
with the aggregate. Require prior conversational and replay smoke success.
Only the coordinator admits one attempt on a quiet machine.

Each fresh process resets context outside the clock for one discarded warmup
and one measured replay. Context 1024, one sequence, F16 KV, Metal, batch
capacity 32, prompt IDs 0 through 15 inclusive, final prompt logits only.
Time through raw lowest-index argmax on full logits, then separately time
15 forced one-token steps with inputs 42 through 56 inclusive, each through
argmax. No inserted tokens, sampling or EOG termination. Exclude loading,
reset, parsing and JSON. Verify 16 in-range winners, stable on reset.
Report first and all cross-engine winner agreements without filtering
disagreements. Fixed inputs prevent divergence. Synthetic replay excludes
tokenization and interactive response costs.

Save 12 independent fair order draws before launch. Each pair has two
sequential fresh processes with no overlap. No optional stopping, trimming,
reruns or treating tokens as independent replicates. Publish every measured
duration in ns and order. Primary ratio per pair is llama.cpp divided by
Tetanus elapsed (prefill + decode). Above one favors Tetanus. Report median,
ranks 3 and 10 inclusive as a distribution-free interval (coverage at least
1 − 2 × (1+12+66)/4096 = 96.14% under independent common-median sampling),
and two-sided exact sign test at 0.05 on non-ties (twice smaller fair binomial
tail capped at one, all ties p=1). It tests equal win probabilities among
non-ties. Interpret the interval conditionally on independent replicates.
Adjacent runs can share host drift. Report per-stage median paired ratios
descriptively, plus 16/prefill seconds and 15/decode seconds in tokens/s.
No stage-specific significance claims.

From a clean reviewed checkout with TETANUS_MODELS_DIR set to the verified
local directory and both binaries built from the reviewed sources, use

```
python3 -B experiments/engine/cli_pair.py runs/llama_replay runs/cli-pair-01
```

An external release binary may be selected via --tetanus with independently
recorded build SHA. Reserve 21 minutes. Use one performance v2 HostProbe
from before digest check through final join including all gaps. Force samples
around each process including warmup and startup. The two inner trials have
no separate swap attribution. Preserve cumulative and per-process system
swap deltas and report adjacent rates (bytes × 1e9 / elapsed ns). Flag every
increase and label the whole comparison swapped if any, retaining all pairs.
Zero remains the goal. Stop at ≥1 GiB cumulative, non-normal admission,
critical pressure, warning sustained ≥3 s, invalid or missing telemetry,
gap >3 s, probe ≥2 s, 60 s per child or 1200 s overall. Kill and reap on
cancellation or failure. Any failure, invalid receipt or incomplete pair
precludes inference. Keep private traces local. No measurement yet.

## Battery run amendment and results

Before collecting data the operator requested battery power. For that run
only, the runner required Battery Power at both endpoints. All other rules
were unchanged. See the [handover and results](../../docs/handover-2027-01-01.md)
and [all 12 pairs](cli-pair/battery.csv). To reproduce the runner from the
repository root at a9aca43, create a local copy and use the same arguments.

```sh
mkdir -p runs/battery
sed -e 's/AC Power/Battery Power/g' -e 's/AC required/Battery required/' -e 's/lost AC/lost battery power/' experiments/engine/cli_pair.py > runs/battery/cli_pair.py
export PYTHONPATH="$PWD/experiments/engine"
```

The local runner SHA-256 was `2b4941eee90a508683cee347476df437e4ed4d2c4a03b68ea66032f6b90e121d`.
Use a fresh output directory. The AC protocol remains unmeasured.

## Four-token prompt integration

Repeat the battery protocol once after enabling the [tested Q4_K and
Q6_K tiles](e07/packed-tile.md) in the CLI session for chunks longer
than one token. Expect less time to first selection by sharing weight
decoding. Keep the one-token kernel and final projection unchanged.
Repeat the installed conversation, reset and two calibration checks
before timing. Use a fresh 12-pair order and the same sign test, interval,
inputs, stops, clocks and power requirement. Report all pairs, swap-outs
and token agreement. Compare prompt times between runs descriptively
only, since the earlier revision was measured in a separate session.

## Packed arithmetic and chat prefix reuse

Repeat the battery comparison once on the integrated build. Expect less
packed-weight decoding overhead per output. Keep the 12 fresh pairs,
timers, prompts, forced IDs, model hashes, power and memory rules above.
Require both independent packed Metal controls, conversation recall and
reset, and both token replays first. Stop on a failed control. Report the
same total latency ratio, interval, sign test, stage rates and token agreement.
The replay resets every session, so it cannot measure reuse across turns.
Treat changes from previous builds as descriptive only.
