# Study 002 · Single-output reservation amendment

Registered 2027-01-01 after the first preflight stopped before any cell.
This is a separate admission under `single-output-v1`. The original
[registration](registration.md) and its [numeric plan](registration.json)
remain frozen. No reuse of failed launches, receipts or model state.
No generation until an independent review of the new preflight evidence
and an explicit second grant.

## Hypothesis and controls

The 8 GiB M2 reached warning pressure after allocating and freeing one empty
Instruct context. The verified Instruct load at `7275e51559761abfa03ff9437381d44c03c75699`
logged global and per-sequence output limits of 512 and 1. Two graph
reservations reported 512 tokens and 512 outputs. MTL0 compute reserved
324.76 MiB and KV 288 MiB. The system counter did not increase. These
observations cannot assign host pressure to a particular buffer.

Request one output globally and per sequence. Each append submits exactly
one logits request at the last position of each nonempty chunk. A row still
contains all 151,936 logits. A dense F32 matrix would occupy
`rows × 151936 × 4 / 2^20` MiB, or 296.75 for 512 rows and about 0.58 for
one. Graph memory can alias other buffers. The calculation is a shape
comparison, not a prediction of resident memory or numerical equivalence.

Expect a smaller Instruct compute reservation. Keep the native 2,048
context, 512 batch and microbatch, F16 KV, four threads, exact checkpoints,
roster, seeds, public choices, full-vocabulary reasoning, closure and final
budgets, answer keys, stop rules and single-checkpoint order unchanged.
No Metal kernel or backend change. Retain all [launch controls](execution.md).

## Checks before any generation

Run the synthetic C policy test with zero and 512 defaults and every chunk
width from 1 through 512. Require one selected output at exactly the final
position. Verify that the pinned library builds the revised shim. A synthetic
test cannot verify that the backend honors the request.

Only after a fresh grant, use the preflight command in the launch controls
at the reviewed revision. This amendment requires the additional argument
`--protocol single-output-v1` in both phases. Use a clean, dedicated checkout.
Retain the same 1,800-second preflight deadline plus setup and 120-second
cell deadline. No decode. Stop on the first guard failure, including warning
pressure or swap change. No retries.

Inspect the private native log for each checkpoint before requesting any
generation slot. Require both reported output caps equal to one, graph
reservations with at most one output, 37/37 layers offloaded, expected
runtime settings, all 324 approved token plans, normal pressure and zero
swap delta. Report Instruct MTL0 compute MiB against the original 324.76,
including a null or negative improvement. Withhold admission on missing
evidence, failure to reduce the reservation, or any guard failure. A
successful empty-context screen cannot establish generation stability.

## Offline evidence

On the M2, `cc -std=c11 -Wall -Wextra -Werror` built the C fixture, which
passed all widths and both initial settings. The trusted local helper
compiled and bound the revised shim with llama.cpp 1.2.0 and GGML 1.4.0.
No checkpoint was opened. The header describes the request, while the
runtime log remains the evidence for actual graph reservation.
