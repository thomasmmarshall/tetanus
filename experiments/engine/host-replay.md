# Offline HostProbe receipt replay

Test whether independent parsing and full-history reduction reproduce the recorded
sample and status counts, high-water swap evidence and observable policy stops.
The controls are generated receipts with normal baselines, exact threshold
boundaries, recorded stops, terminal evidence and planted contradictions.
Require exact agreement on integer bytes and classifications. Stop at the first
contradiction. This synthetic check has no model, hardware, calibration data or
sealed evaluation data.

Use the independently recorded job mode and status. Provide the independent
absolute deadline only when available. The replay does not infer it from the
first sample or a nominal duration. A result describes recorded host evidence.
The receipts cannot establish job success, authentic provenance, the timing of
unrecorded polls or cancellation and teardown. Keep inputs private.

## Policy selection and rate evidence

Use `--policy v2` only for independently registered v2 jobs. The CLI defaults
to v1. Synthetic controls predict that a v2 performance job continues with
a swap flag below 1 GiB, equality stops every v2 class, and stopped evidence
remains stopped. Compare expected integers and classifications exactly, and
stop verification at the first mismatch.

For each pair of adjacent completed samples, including a completed terminal
sample after a latch, the replay records `from_sample`, `to_sample`,
`swap_bytes` and `elapsed_ns`. The rate in bytes/s is
`swap_bytes * 1000000000 / elapsed_ns`. It is an interval average of system
activity. Pairs with a missing completion, nonpositive elapsed time, page-size
change or counter decrease have no rate entry. No rate is inferred over a
missing pair. Rates do not change the policy decision.
