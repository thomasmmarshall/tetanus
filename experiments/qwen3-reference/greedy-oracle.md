# E10 independent greedy calibration

**Hypothesis.** Three fresh CPU forwards can supply a complete, independently
replayable prefix chain for a later forced-prefix diagnostic. Require exactly
three validated last-position rows per named output and exact reconstruction
of all three winners and file digests. This job makes no candidate comparison.

## Frozen controls

Use the [baseline manifest](../baseline-models.lock) Qwen3 1.7B Q4_K_M,
revision `daeb8e2d528a760970442092f6bf1e55c3b659eb`. Each fresh process verifies
the open file length and SHA-256 before decoding. Use the existing
[GGML and PyTorch graph](gguf_oracle.py) on the physical M2, system
Python 3.9.6, PyTorch 2.0.1, one CPU thread and trusted GGML 1.4.0
library SHA-256 `c4c89acdfe0aa6bd4fddc01002b5d3a67b01758e32b0c1c1c5c794b9cfced624`.
No build, warmup, random seed, cache reuse, template, EOG filtering or sampling.
Calibration only. No development or sealed input, fitting or acceptance bounds.

Start with [0]. On each forward require every prefix row of all 19 activation
matrices at [registered widths](run_gguf.py) and all 151,936 raw logits to be
finite. At position i select the smallest ID attaining max(logits[i]). Append
that ID to form the next input. Thus the second and third calls receive
[0, a] and [0, a, b]. No expected ID is supplied.

## Separate coordinator job

Record the reviewed source SHA and grant before running once on a clean
checkout. Resolve the local model directory and trusted GGML path before
dispatch. The supervisor records the commit, Python, platform, model and
library identity, exact commands, worker statuses and resource records.

```sh
/usr/bin/python3 -B experiments/qwen3-reference/greedy_oracle.py \
  --released --model "$TETANUS_MODELS_DIR/qwen3-1.7b.gguf" \
  --ggml /opt/homebrew/opt/ggml/lib/libggml-base.dylib \
  --output-dir runs/greedy-oracle-01
```

Apply [correctness monitoring](../engine/memory-policy.md) from baseline to
terminal with a 420 s job limit, 120 s per worker, a 100 ms poll interval,
one-second sample cadence and two-second probe budget. Force samples around
every worker. Record all swap increases, including teardown. Stop on monitor
failure, cancellation, timeout, invalid data, digest mismatch, command failure
or changed checkout. Terminate the process group and reap the worker on abort.
Retain partial evidence privately. No automatic retry.

Keep the entire fresh directory private. Only after successful exit freeze the
printed SHA-256 of `receipt.json` in the separate rollout registration.
`greedy_oracle.load_frozen(receipt_path, expected_sha256)` rechecks that
external digest, resource file, all three traces and model verification files,
recomputes the prefix chain and returns three dictionaries with last-position
residuals 000, 013, 027, final norm and logits. No oracle launch during replay.
Run `python3 -B experiments/qwen3-reference/test_greedy_oracle.py` for
synthetic checks. No speed or quality inference follows from this fixture.

## Calibration result · 2027-01-01

The coordinator ran the registered command once at
`4baed7bf016d8c28627f5d7d39594fc03ef09827` on Apple M2, macOS 27.3.1
arm64. All three CPU workers exited zero with empty stderr. The frozen
receipt SHA-256 is
`d3b5925e845816ce7c2bc78ca21853099fa7889a573d513f9b2421bf883f0f89`.
Offline replay verified the model identity, verification files, resource
record and trace digests, reconstructed all three prefixes and recovered
160,128 F64 values per selected position across the five retained outputs.

| Position | Input IDs | Winner | Runner-up | Logit margin | Swap increase (bytes) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | [0] | 74592 | 25 | 3.751591363835683 | 0 |
| 1 | [0, 74592] | 25 | 198 | 0.6022289837281463 | 0 |
| 2 | [0, 74592, 25] | 576 | 1096 | 0.04338142865776007 | 0 |

Rank the last raw vocabulary row by descending logit, breaking ties by
ascending ID. The margin is the first logit minus the second. The smallest
margin occurred on the third draw. These values describe the independent
reference only. They set no tolerance and establish no candidate agreement.

All 17 raw host observations, including six forced worker boundaries,
reported normal pressure (1) and 3,597,052 cumulative swap-out pages of
16,384 bytes each. The longest probe lasted 12,610,667 ns and the largest
gap between completions was 1,082,700,000 ns. Terminal telemetry recorded
no error or swap flag. The archive lacks the absolute deadline origin, so
offline replay cannot independently verify that deadline. Raw traces,
machine logs and the receipt remain private.
