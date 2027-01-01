# E01 · Observed llama.cpp controls

Both controls passed the [replay contract](protocol.md). Each ran pp512 and tg128 in separate processes, in order A then B. The [four aggregate records](readiness.csv) preserve the workload hashes, work counts, cache boundaries, environment and swap deltas.

| Workload | Seed | Submissions | Requested logits rows | Cache depth | Effective batch and microbatch |
| --- | ---: | ---: | ---: | --- | --- |
| pp512 | 512 | 1 | 1 | 0 to 512 | 512 and 512 |
| tg128 | 128 | 128 | 128 | 0 to 128 | 256 and 256 |

All four receipts matched the expected IDs, positions, sequence, flags, fixed-count termination and settings. All 28 transformer layers, the output projection and F16 KV cache reported Metal placement. Flash attention was enabled. No request was interrupted. Pressure was normal and thermal state fair at every boundary. Both native and enclosing system swap-out deltas were zero for every request, including startup in the enclosing interval. Do not add overlapping counters.

## Reproduction record

The coordinator ran the screen once on a physical Apple M2, macOS 27.3.1 build 26C91, at commit `75f468ac42d54aa0d07cfcd560c1bd9de9572e3a`. The [manifest](replay.json) pins Qwen3 1.7B Q4_K_M revision `daeb8e2d528a760970442092f6bf1e55c3b659eb`, 1,282,439,264 bytes and the verified SHA-256. Both controls used llama.cpp build 13368 at `7b923e60a`, four threads, llama 1.2.0 and GGML 1.4.0. The [launcher](adapter.py) built the Objective-C adapter with Clang, C11, -O2, -Wall, -Wextra, -Werror, ARC, Foundation and pkg-config GGML flags. It checked the open model file before each child launch.

In a reserved slot, use a new local directory for each arm and workload. The screen used `python3 -B experiments/engine/e01/adapter.py DIRECTORY --model MODEL --workload WORKLOAD --requests 1` four times, stopping on the first failure. For each control combine the two receipt-0.json files by union of the disjoint workload maps at the root and under control, requiring identical remaining fields. Run `python3 -B experiments/engine/e01/check_replay.py check A.json B.json`. The check exited zero. The aggregate CSV takes the counts and hashes from that summary and subtracts each before counter from its corresponding after counter in requests.jsonl. Pressure and thermal states come from environment.jsonl.

This screen checks the control workload. It does not compare model outputs, validate Tetanus execution, or qualify the six-request E00 process lifecycle. No latency or energy conclusion follows from a single request per process. Raw diagnostics and durations remain local.
