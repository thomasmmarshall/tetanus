# Study 001 citation telemetry

The [citation protocol](citation.md) requires a verified model and explicit system swap-out evidence. The existing diagnostic runner could miss the final episode sample if inference raised an infrastructure error, because it sampled after the episode returned. The citation helper tests both samples with deterministic fake counters. Require matching page sizes and a nondecreasing counter, preserve the original exception on abort and record any positive delta. Reject changed manifest records and changed settings. Stop on a failed check. The synthetic test does not start the server, access model weights or measure swap.

## Integration

- Use a fresh directory under ignored `runs/` for server logs, episode rows and metadata. Pass a shared single-argument event writer that serializes each dict as one JSON line and flushes it. Treat a write failure as an infrastructure failure.
- Call `record_provenance(write_event, ...)` before launch with the full runner SHA, hardware, OS version, build flags, backend version, Python version and the actual effective settings. The helper checks the settings against `SETTINGS` and records the operator-supplied environment details.
- Enter `process_swap(write_event)` before model verification. Inside it, use `pilot.server("qwen3-4b", verified=verify_manifest(write_event))`. The observer checks the exact registered lock entry after the pilot verifies bytes and size and before the backend starts. Exit the process window after the server context exits.
- For each registered job, initialize the row with `family`, `world`, `guide` and `worksheet`. Use `episode_swap(row, write_event)` around inference and scoring with fresh history. On successful exit the row gains integer `swap_pages` and boolean `swap_increased`. Write the completed episode row only after that exit. Budget stops that return predicted failure rows still produce normal swap events.
- Stop on infrastructure or verification errors and retain the local logs. There is no separate warmup completion in the registered schedule. Startup is inside the whole-process window.

## Event records

`provenance` records runner and environment details and `settings`. `manifest_verified` records the model ID, source repository, revision, source filename, size and SHA-256. Neither event includes the local model path.

Each `swap` event records scope (`process` or `episode`), before and after counters, page size in bytes, and status (`completed` or `aborted`). An episode event includes its four identity fields under `episode`. A valid sample pair adds `swap_pages` and `swap_increased` even on an aborted window. Missing samples use null for the unavailable counters and omit delta fields. Exceptions include `error_type`; a failed final sample or invalid pair adds `telemetry_error`. Aborted episode events are diagnostic records. They never replace completed outcome rows. A positive delta flags system-wide activity, which includes other processes.
