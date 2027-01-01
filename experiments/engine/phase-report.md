# Phase-v1 offline report

## Protocol

Hypothesis. A complete, independently pinned phase-v1 receipt supports a
lossless reduction of ordered memory boundaries and exact decomposition of
system swap deltas. It neither evaluates operational acceptance nor attributes
system activity to a phase.

Use only invented receipts for the control. Exercise both pool settings,
a falling current footprint with a rising lifetime maximum, signed allocation
deltas, nonzero sampling gaps, and swap increases inside and outside schedules.
Require exact deltas, index alignment and decomposition of total swap bytes.
Reject unreadable, incomplete, malformed, identity-mismatched or stopped
receipts without emitting any rows. A critical pressure sample contradicts
the completed status under the registered stop contract. Stop at the first
discrepancy. No physical run, model load, seeds, or empirical timing.

Supply commit, executable PID, page size, pool and supervised status
independently of the receipt. Pass completed only after successful supervised
completion including postflight. Worker exit alone is insufficient. Pin the
device registry ID independently if available, or explicitly use `receipt-only` and treat that field as unverified. Matching the supplied
identity does not independently establish how the file was produced.

The baseline has no previous sample. The gap is current begin minus previous
end, and a new lifetime high is a strict increase over the previous sampled
maximum. Compare footprint and Metal allocation to both previous boundary and
the current schedule upload. Absolute pressure and peak are preserved. Swap
bytes are page-count differences multiplied by the stated page size.

Attribute intervals mechanically by their endpoints. The first schedule starts
at verified source and subsequent schedules start at the previous serialized
boundary. Each ends at its own serialized boundary. Report baseline to
verified source and last serialized to final separately and require that all
segments sum to final minus baseline. A pool-disabled receipt has no drained
boundaries. These rules describe sampled counter changes, not events or
residency between samples.

## Offline invocation

```sh
python3 -B experiments/engine/phase_report.py RECEIPT \
  --commit EXPECTED_SHA --pid EXECUTABLE_PID --registry-id receipt-only \
  --page-bytes PAGE_BYTES --pool false --status completed > REPORT.json
```

The JSON report preserves the original header and ordered absolute fields.
`complete` describes reduction success. It permits positive swap or warning
pressure and makes no measurement acceptance decision. Failure returns status
one and a classification-only JSON object. Keep receipts and generated reports
local.

Run `python3 -B experiments/engine/test_phase_report.py` for synthetic coverage.
Both tests passed, including both pool modes, previous and uploaded deltas,
rising peak despite a drop, exact swap decomposition, incomplete input,
identity mismatch and critical-pressure completion mismatch.
