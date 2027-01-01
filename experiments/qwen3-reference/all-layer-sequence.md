# Three-position Qwen3 all-layer Metal adapter

The adapter extends the first-position diagnostic to calibration token IDs
`[0, 42, 42]` at positions 0 through 2 and accepts only the registered
partitions `[3]`, `[1,2]`, `[2,1]` and `[1,1,1]`. Each invocation starts
with fresh poisoned KV storage. It borrows just rows 0 and 42 from the
manifest-verified Q4_K embedding table and copies them directly into two
packed rows in a shared Metal buffer. The repeated token uses the same
row. The first-position entry returns its five one-row outputs.

Each chunk uses one serial encoder for embedding, 28 layers, final
RMSNorm and raw vocabulary projection. The encoder uses checked spans
for absolute positions, per-layer caches and active output rows. The
queue, traced pipelines, weights and arena are reused across chunks.
The next chunk begins only after the previous command completes and
host validation succeeds. Validation checks guard bytes, inactive
tails, finite rows and actual pre-cache K and V against their layer-zero
half stores. At completion, the finite check covers the physical slots for
the chunk. Reused scratch only contains its last writer, so the check
cannot establish finiteness for each earlier layer before reuse. A compact
snapshot detects earlier cache and retained-row changes. The old
snapshot is discarded before taking a new one or allocating final output
vectors. The Rust owners of the immutable Metal buffers also drop before
sequence output allocation. The arena remains owned through readback.

The calibration hypothesis is that all four schedules produce finite
rows with intact caches and retained prefixes. Preserve three token-major
rows at each of residual layers 0, 13 and 27, final normalization and
the full 151,936-logit projection. Measure differences between partitions
within Metal and compare each row against the independent archived
controls. Stop on a wrong model pin, invalid partition or binding,
command failure, changed prefix, guard or untouched tail, failed
same-source rounding, nonfinite output, any increase in swap-outs or
a failed supervisor memory guard. No seed is used. The worker and
supervisor own physical admission, receipts and archive comparisons.

The host regressions use synthetic data only. The packed row test uses
padded source rows with unique marker bytes and checks borrowed offsets,
the compact extent, repeated-ID mapping and early failure for a missing
row 42. The readback and integrity helpers supply separate host controls
for immutable prefixes and malformed arena data. The output-capacity
regression checks that each vector reserves exactly its returned payload.
This adapter change used no model load or experimental GPU run.
Cross-backend numerical parity remains Unchecked.

[Prior work](../../docs/prior-art.md#e10-all-layer-sequence-adapter--2027-01-01)
