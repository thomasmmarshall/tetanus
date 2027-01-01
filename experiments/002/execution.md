# Study 002 · Physical launch controls

Offline hypothesis before testing. A fixed blocked dispatcher should export exactly 324 unique cells with identical seeds per case, reject changed exports and token plans, and retain the attempted prefix and all omitted cells on an abort. Use synthetic sessions with valid, truncated and invalid receipts, injected timeout, swap increase and counter decrease. Stop on a missing control or mismatch. No physical data collection under the offline tests. Independent development scoring, proposed public thresholds and the original invoice gate remain unchanged.

## Two separate admissions

Use the [single-output amendment](output-reserve.md) and its additional
review criteria for all new launches.

Use a fresh, private, clean checkout at the exact reviewed commit. Keep the
trusted local build environment and models stable. Only after the coordinator
grants the preflight slot, set SHA to the approved full commit and MODELS to
the absolute main checkout models directory. Run from the checkout root.

```sh
python3 -B experiments/002/launch.py preflight --protocol single-output-v1 --models "$MODELS" --released-commit "$SHA" --mac-slot-granted
shasum -a 256 "runs/002-preflight-$SHA/approval.json"
```

Reserve 35 minutes including setup. The supervised preflight has a 1,800
second limit. It opens two verified checkpoints sequentially and allocates
one empty context each. It never decodes. Inspect the private event log,
including pressure, swap, template and token counts, context headroom and
coverage. Submit the receipt digest and findings for separate approval.
A failed preflight cannot authorize generation.

Only after a fresh grant for that digest (APPROVAL) and SHA, in the same
checkout and environment, invoke the [registered run](registration.md).

```sh
python3 -B experiments/002/launch.py run --protocol single-output-v1 --models "$MODELS" --released-commit "$SHA" --preflight-sha256 "$APPROVAL" --mac-slot-granted
```

The supervisor verifies the receipt, shim and toolchain metadata, then
recomputes each token fingerprint before generation. The checkpoint digest
covers the embedded tokenizer. The library inventory hashes local llama
and ggml package libraries. It does not establish actual placement of every
tensor or identify all transitive system libraries.

Allow four hours for the supervised run plus setup. Each cell has 120 seconds.
Include model verification, loading and teardown in the sweep and run windows.
A fresh spawned worker owns one checkpoint per sweep. The worker receives the
public prompt and vocabulary, settings and token attestation. Only the parent
has the key for independent scoring. No replacement attempts.

## Local records

Keep runs/002-PHASE-SHA private. The launcher refuses an existing destination.
process.log holds native diagnostics. events.jsonl records command, provenance,
worker setup, peak resident bytes on normal teardown, per-cell proofs, receipts
and coverage. Swap counts are system pages. Each delta is the after count
minus the before count. Samples also compare adjacent readings across window
boundaries. Stop on pressure other than normal, any counter change, missing
telemetry, deadline, token drift or backend failure. These are boundary
samples and cannot exclude transient pressure. A failed guard withholds
comparisons even if a receipt has already been verified. Only a completed
generation grid yields outcomes.json. Retain all local files on failure and
notify the coordinator as soon as the worker exits.

## 2027-01-01 physical preflight · stopped at post-load pressure guard

The released no-decode preflight ran once from commit
`7275e51559761abfa03ff9437381d44c03c75699` on Mac14,2, Apple M2,
8 GiB RAM, macOS 27.3.1 (26C91). The registration SHA-256 was
`6803b4e1ca74607c94211beb37ae53b5a657265c6d2ea1b1b702568436826b90`.
The Metal shim SHA-256 was
`abaa04336301d8d666ce322f42c769523c14f06e6abdd736868fe86cb3b2c482`.
The build used Apple clang 21.0.0 (clang-2100.3.34.2) for arm64 with
`-std=c11 -O2 -Wall -Wextra -Werror -dynamiclib`, llama.cpp 1.2.0 and
ggml 1.4.0. The registered checkpoints and revisions are pinned in
[candidates.lock](candidates.lock). The recorded launcher arguments were
`experiments/002/launch.py preflight --models <trusted-model-directory>
--released-commit 7275e51559761abfa03ff9437381d44c03c75699 --mac-slot-granted`.
The local model path is elided.

The process and first sweep opened at host pressure level 1. Instruct
Q4_K_M loaded in 13,873,739,208 ns according to the worker load event.
The first pre-cell sample recorded pressure level 2. The guard stopped the
preflight before the first attempt. Pressure remained at 2 in both closing
samples. All five boundary samples recorded 3,581,836 cumulative swap-out
pages at 16,384 bytes per page, a delta of zero. The first sweep and
supervised process windows closed after 13,937,412,125 ns and 13,948,043,875 ns
respectively. These intervals describe the aborted preflight.

The final ledger marked 0 attempted, 0 prepared and 324 unexecuted
(108 per arm). Thinking did not load. No decode, approval or outcomes
were produced. This establishes the observed stop on the registered
host and leaves token fit, generation, throughput and model quality
unassessed. Raw events and diagnostics remain local.

## Synthetic evidence

Run `python3 -B experiments/002/test_dispatch.py` with no weights. Eighteen
tests passed using the checked-in manifest and all seven development exports.
A fake two-phase launch wrote a private approval and a 324-row scored grid.
The order fixture checked every arm, canonical index and seed. Injected
truncations stayed in the denominator, and the all-truncated grid had zero
correct answers. Mismatched token lengths, device changes and missing or
ambiguous telemetry stopped execution. Startup failure after the first
sweep preserved 18 attempts and 306 unexecuted cells. The fake worker tests
exercise policy and serialization. They provide no evidence of physical
compatibility, throughput or model quality.

A ready socket can hold only part of a worker response. Bound the entire
frame by the original deadline, including each subsequent read. Exercise
partial messages with the peer still open and a full round trip using spawn.
A cell becomes verified only after closing telemetry and the deadline check
pass. A failing closing sample leaves a fatal attempt outside scored rows.
Check the first allocated context against the exact limit before decoding.
