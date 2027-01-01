# First-position archive replay

This offline extension of the [CPU capture](protocol.md#pinned-first-token-cpu-capture)
uses the [original receipt](first-token-aggregates.json). It runs no inference.
The hypothesis is that the archived CPU and independent F64 traces can reproduce
the published CPU diagnostics exactly before a third trace is compared.

Call `layer_compare.load_archives(cpu_path, reference_path, verification_path)`
with local paths. Require the pinned manifest identity, widths and all three file
digests. Replay the CPU comparison against row zero of the validated calibration
sequence [0, 42, 42]. Stop on any receipt or provenance mismatch.

Call `layer_compare.compare(archives, metal_path)` with a separate JSON file
using the CPU schema, token [0], the pinned model SHA-256 and precision
`metal-f32-f16-kv`. Require one finite row each for `000.residual`,
`013.residual`, `027.residual` and `final_norm` (2,048 values each) and
`logits` (151,936 raw values). Reject duplicate fields, malformed rows and
values that overflow F32. Keep all input files local.

For each matrix compare the candidate to each control using the same
JSON decimal values as the receipt, parsed as Python floats. Report
max |d| and sqrt(sum(d²)/n) for coordinate differences d, and the first
maximizing logit index in each arm. These are diagnostics with parity
**Unchecked**. They do not establish bitwise equality, causal attribution
or acceptance thresholds. No timing, seed or hardware measurement.

Run `python3 -B experiments/qwen3-reference/test_layer_compare.py` for
synthetic replay, last-coordinate perturbations and malformed inputs.
