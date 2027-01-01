# Three-position archive comparison

**Hypothesis.** For [0, 42, 42] at positions 0, 1 and 2, changing the
boundaries of serial Metal requests preserves the F32 bits at each captured
coordinate. The archived independent F64 calibration remains a separate
diagnostic control. No model run or hardware measurement occurs here.

Use `layer_sequence_compare.load_archives(reference_path, verification_path)`
with the [first-token receipt](first-token-aggregates.json). Require both
file digests, model identity, Torch version and the full [calibration
schema](protocol.md). Check every activation and logit row for shape and
finite numbers, including stages outside the five comparisons.

Call `compare(archives, metal_path)` on a local JSON object with keys
`3`, `1+1+1`, `1+2`, `2+1`. Each value uses the [Metal trace
schema](layer-compare.md) with all three tokens and rows. Check 2,048
elements per row of each residual (layers 0, 13 and 27) and final norm,
plus 151,936 raw logits. Reject malformed fields, nonfinite values or
provenance mismatches. Restore the shortest F32 decimals to binary32.
Stop on any bit mismatch against schedule `3`, including signed zero.

For each position and output report max |d| and sqrt(sum(d²)/n), where
d is widened Metal F32 minus archived F64 at the same coordinate. Report
the first maximizing logit index per arm. Parity remains **Unchecked**.
The calibration comparison establishes no tolerance or development result.
Raw rows stay local.

Run `python3 -B experiments/qwen3-reference/test_layer_sequence_compare.py`
for deterministic synthetic checks. No random seed is used.
