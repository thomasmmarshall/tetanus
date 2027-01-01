# Native replay contract · Study 002

Hypothesis for this offline software check: a backend can reproduce the
handwritten schedules in replay.json under both whole and split prefill.
Compare every sampled position, eligible set, selected ID, append, stop and
count exactly. Stop on any mismatch. No randomness, weights or study inputs.
Run from the root with `PYTHONPATH=experiments/002 python3 -B -m live.test_replay`.

Each case starts with empty KV. Concatenate the named prompt and tail
at zero-based absolute positions. Force these IDs for teacher forcing,
then separately compare the controller's actual appends. Split prefill
after four tokens or feed it whole. Each position sees itself and earlier
IDs only. Request the final row of each chunk and each singleton append.
Only sample at listed positions, including the last prefill position.
A forced closure consumes a position without sampling the preceding row.
Never add BOS, normalize bytes or reuse KV across schedules.

Rows are [absolute position, allowed IDs or null, raw score overrides,
expected winner]. Expand to 151936 F32 scores with default -10. No softmax.
Null excludes every synthetic EOG. Otherwise use exactly the listed trie
successors. Reject nonfinite eligible scores. Break ties by lowest ID.
The result array gives reasoning, boundary and final counts, reasoning stop,
final stop and answer. Charge the final EOG without appending it. A label
without its terminator earns no answer. The exhaustion case deliberately
shortens the final cap after preparation to test the controller alone.

Only control IDs follow the study template. Ordinary pieces, alternate EOG,
scores and small caps are synthetic. Before native use independently verify
both pinned artifacts and template hashes, compare complete prompt and
label ID tuples and all EOG flags per vocabulary, and compare full raw
rows against an independent numerical oracle under a reviewed tolerance.
Require fresh versus streamed KV parity and pressure, swap and teardown
checks. This exercises Python policy with a substitute vocabulary and
sampler. It establishes neither C nor engine parity and changes no registration.
