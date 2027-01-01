# Study 002 exact development token inventory

The hypothesis is that one or both candidate context capacities can hold the
complete registered development roster and each arm's full generation reserve.
The inventory reports exact prompt length and required capacity for all 324
cells, alongside counts above 1024 and 1536 per arm. Required capacity is the
rendered prompt plus the registered reasoning cap, closure token for Thinking,
and 16 final tokens. The Thinking-512 reserve is 512 + 1 + 16 = 529 tokens,
leaving 495 and 1007 prompt tokens at the candidate capacities.

Use the original 2048 rendering and identical token validation and fingerprint
logic from the live preflight. The parent sends only public requests and verifies
the full roster independently. Each checkpoint runs in a separate worker using
full uncached verification and the same open descriptor in a vocabulary-only
loader. The worker never allocates a context, runs a forward pass, or receives
scoring keys. Its output is neither an approval nor a generation receipt.

A dedicated physical Mac grant and reviewed commit are prerequisites. The
supervisor uses one 180-second deadline covering verification, vocabulary load,
tokenization and worker teardown for both checkpoints. Check pressure and swap
before and after the full inventory and each checkpoint, and after its vocabulary
opens. Abort on the first bad sample, invalid proof, timeout or worker failure.
Only a complete clean run emits the cell inventory and aggregate. Keep raw
events and process diagnostics in the private, ignored output directory. Use the
registered exact model paths and a trusted checkout and toolchain.

After a separate grant, from the clean released checkout:

```sh
python3 -B experiments/002/inventory.py --protocol vocabulary-inventory-v1 \
  --models /absolute/path/to/models --released-commit FULL_REVIEWED_SHA --mac-slot-granted
```

The command creates a new run directory and rejects an existing one. Building the
shim and validating the frozen export precede the 180-second inventory. Report
the full roster's measured lengths before proposing any change to context or
study controls. An arithmetic fit does not establish physical memory fit.

## 2027-01-01 physical vocabulary inventory

The admitted `vocabulary-inventory-v1` ran once at
`c86e6dbd7edc6de04d027d6699bd2b3fef04d525` on Mac14,2, Apple M2, 8 GiB RAM,
macOS 27.3.1 (26C91). The registration SHA-256 was
`6803b4e1ca74607c94211beb37ae53b5a657265c6d2ea1b1b702568436826b90`.
The shim SHA-256 was
`38742f672b3966f9d94312c296f108a6c89e599c5cf91b205902a9414801ce9c`.
The shim build used Apple clang 21.0.0 (clang-2100.3.34.2), llama.cpp 1.2.0
and GGML 1.4.0 with `-std=c11 -O2 -Wall -Wextra -Werror -dynamiclib`.
Both checkpoints and revisions are pinned in [candidates.lock](candidates.lock).

| Arm | Cells | Max prompt | Full reserve | Max required | Above 1024 | Above 1536 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Instruct | 108 | 201 | 16 | 217 | 0 | 0 |
| Thinking-128 | 108 | 203 | 145 | 348 | 0 | 0 |
| Thinking-512 | 108 | 203 | 529 | 732 | 0 | 0 |

The [aggregate prompt-length histogram](prompt-lengths.json) counts lengths
by arm across the 324 cells. Its canonical SHA-256 is
`2181d0a0222c1ed496828cc4e5639020878ca00f21b8bbde8e40aa6d1d117278`.
Recomputing counts from the local event stream matched the artifact.
The supervised inventory window lasted 7,087,155,334 ns. All eight boundary
samples recorded normal pressure and 3,586,336 cumulative swap-out pages
at 16,384 bytes per page, for zero swap-out growth.

Both candidate capacities cover the measured token requirements. The
vocabulary-only run exercised no context allocation or forward pass and
establishes no physical memory fit, throughput or generation readiness.
No approval or generation receipt was produced. Per-cell events and
native diagnostics remain local.
