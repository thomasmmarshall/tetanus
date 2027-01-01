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
