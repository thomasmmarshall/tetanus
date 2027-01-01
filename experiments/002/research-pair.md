# Research-pair768-v1 · 2027-01-01

Hypothesis: sequential Instruct and Thinking workers can reproduce all
324 development token plans with the registered templates and reserves
while remaining below the research swap and pressure stops. Require exact
fingerprint equality, no omitted cells, two successful worker exits,
effective runtime checks, complete telemetry and a valid terminal pair.
No decode, logits, generation authorization or changes to the registered
study, prior failures or 16/20 invoice gate.

## Basis and controls

The [768 diagnostic](final-capacity.md) at
`aba6c7361a20b599cc130264cda9b661cea91400` completed one empty Instruct
context with zero additional swap. Its terminal warning did not prove
recovery. Require a new normal baseline. The [1,024 observation](memory.md)
recorded 92 MiB growth. Neither observation predicts a second model load.

Verify both [pins](candidates.lock) from the open descriptors. Keep the
M2 8 GiB, verified toolchain, single output, Metal, F16 KV, four threads,
seed 20270101 plus case index and greedy policy. One sequence, 768
positions, batch 512, microbatch 64. Only the preflight context and
microbatch differ from the registered 2048/512 runtime. For each worker
retain eight allocation barriers and free the validated empty context
before preparing the public requests. Use fresh processes and require
confirmed first exit before starting Thinking. Do not share model state.
No sealed cases or selection. The original registration and exports
are checked without rewriting them.

For each case compare the existing token fingerprint over every prompt ID,
label path, thought end, closure, final end and total required positions.
Use SHA-256 of compact sorted JSON mapping arm/case keys to those hex
fingerprints. The independent reference is the [vocabulary-only
inventory](inventory.md) at `c86e6dbd7edc6de04d027d6699bd2b3fef04d525`.
Check the prefix of 108 Instruct cells before advancing and the entire
324-cell set after both Thinking budgets. Digests in that order:

- `dcd59903f1fa551e832b7870a00284def1b54e68aeb70222e0491a80ab520159`
- `3679db4a64e7feb5ac05e6e88e9ee30592e42229d408fff2b36a25d48b272763`

Instruct reserves 16 final tokens including EOG. Thinking reserves 128
or 512 tokens plus one closing delimiter and the same 16 final tokens.
The maximum requirement is 732. Retain all local attempts and omissions,
including the unfinished request on failure. No receipts or approval file.

## Stop and dispatch

Use the [shared research class](../engine/memory-policy.md) across both
pins without baseline reset. Start normal. Stop at 64 MiB cumulative
including equality, 128 MiB trailing 10 s, 256 MiB total, immediate critical
pressure, 3 s of warning, missing or invalid telemetry, counter reset,
stale sample, invalid barrier or proof, cancellation, unresponsive worker
or deadline. Flag every swap increase. Use the [host sampler](../engine/host-probe.md)
with 1 s cadence, 2 s probe limit, 3 s maximum completion gap, forced
barrier samples, a between-worker sample and terminal capture after join.
Use one monotonic 180 s deadline including baseline and teardown, and
a 5 s request deadline. Kill and join on failure, retain the original
stop with cleanup errors. Preserve the exclusive slot until teardown is
confirmed. No retries. Raw records stay local.

Require a clean dedicated checkout at the reviewed merged SHA and
a fresh coordinator grant. Reserve five minutes including setup. Run once.

```sh
python3 -B experiments/002/research_pair.py --protocol research-pair768-v1 --models "$MODELS" --released-commit "$SHA" --mac-slot-granted
```

## Physical result · 2027-01-01

**Preflight failed at the Thinking allocation barrier.** Cumulative
system swap-outs reached 93.0625 MiB against a 64 MiB research stop.
All 108 Instruct proofs matched the earlier inventory individually and
as a set. No Thinking requests were sent. The omission ledger contained
exactly the 216 remaining keys, 108 per budget. No decode, quality
measurement, generation approval or retry.

One authorized invocation at
`9c7597afe23e8cb16f245115412d99440353b1a9` on Mac14,2, Apple M2, 8 GiB,
macOS 27.3.1 (26C91). Apple clang 21.0.0 (clang-2100.3.34.2),
llama.cpp 1.2.0 and GGML 1.4.0 with
`-std=c11 -O2 -Wall -Wextra -Werror -dynamiclib`. Registration SHA-256
`6803b4e1ca74607c94211beb37ae53b5a657265c6d2ea1b1b702568436826b90`,
shim SHA-256
`0080a42079ef8eccbe390b10d714f059caf1f13dc0050471efc2fa1f66c95fc2`.
Both verified pins reported 37/37 layers offloaded, context 768,
batch 512, microbatch 64, Metal KV 108.00 MiB, Metal compute 11.19 MiB
and CPU compute 3.19 MiB. These are reservations.

The [24 host observations](research-pair.tsv) use nanoseconds from
baseline probe start. Named barriers report child peak RSS in bytes
before the forced host pair. A dash means no RSS reading. The first
worker joined with exit 0 before the between-worker sample. Warning
pressure persisted at that sample and returned to normal by Thinking
spawn. All readings through the poll immediately before the Thinking
load barrier showed 3,597,052 cumulative swap-out pages.

| Sample | Thinking edge | Pressure | Additional pages since baseline | MiB |
| --- | --- | ---: | ---: | ---: |
| 22 | Loaded | 2 | 964 | 15.0625 |
| 23 | Allocated | 2 | 5,956 | 93.0625 |
| 24 | After join | 2 | 5,956 | 93.0625 |

Growth was `(3,603,008 − 3,597,052) × 16,384 = 97,583,104` bytes.
The supervisor withheld the allocation acknowledgement and killed the
second worker. It joined with exit −9. Parent exit was 1. The terminal
exception repeated the latched stop. The final pair was captured without
a separate telemetry failure. No graceful Thinking release was observed.

The longest probe took 18,338,500 ns and maximum completion gap was
1,094,238,834 ns. Offline replay of the host evidence using
`experiments/engine/replay_host.py` with research mode, stopped status
and the recorded absolute deadline returned `stopped-or-incomplete`.
Both the recorded and independently observed first stop were
`research-swap` at sample 23. Worker events separately established exit
order. Poll history and precise join timestamps cannot be reconstructed.
The common baseline and sequential order cannot isolate the cause of
swap growth or establish that one checkpoint needs more resident memory.
