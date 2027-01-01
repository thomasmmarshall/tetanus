# Shared macOS host sampling

A supervisor creates one `HostProbe(directory, monitor)` per job. Use a fresh
child directory under an existing private local run directory. Call `start()`
before launch, `poll()` at intervals of at most 100 ms between samples and
`sample()` for a synchronous barrier. Each sample resets the next due time
to one second after its start. Between observations the monitor checks the
job deadline and staleness. The supervisor handles cancellation and worker
group teardown, then calls `finish()` once in a finally block, even on a
failed baseline. Failure to create the directory prevents all sampling.

Each pair shares a two-second monotonic budget. The sampler redirects both
command streams to numbered local files before evaluating results. A completed
pair passes its completion timestamp, page size, absolute system swap-outs and
pressure level to the monitor. A command failure, malformed telemetry or policy
stop raises ValueError or OSError. Cancellation propagates. The monitor owns
mode-specific thresholds. A latched failure still allows the final pair to be
recorded without another monitor call. Finish propagates the failure.

For comparable counters, cumulative swap bytes are (current pages − initial
pages) × initial page bytes. Preserve the highest observed increase on reset.
`flagged` means an observed increase, independent of whether policy stops.
Zero with failed telemetry cannot establish absence of swap. Local status.json
records the first failure and any terminal sample failure separately. Keep
all raw files local. Tests substitute a synthetic command source and clock.
No workload, physical measurement, inference or random seed.
