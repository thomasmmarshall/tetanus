# E10 all-layer logical allocation high-water

## Protocol

The independently reconstructed three-position traced arena should reconcile
exactly with the guarded layout, even when one position is active. The peak
is the reservation for the complete arena. Compare the traced and untraced
layouts, a single active position and all three positions, and keep the
all-layer KV cache distinct from active chunks and copied output rows.

Before running the host accounting, partition the arena into unique physical
ranges for caches, retained taps, final normalization and logits, and reusable
scratch. Derive the expected byte count of each class from independently
specified tensor extents and backing multiplicities. Sum disjoint payload and
guard bytes and compare with the layout reservation. Include the negative
control in which an active binding's size is substituted for full capacity.
Stop on the first mismatch in extent, alias, or partition. Reuse the existing
span audit for declared bounds and lifetimes.

Track the resident checkpoint vector and host readback separately from immutable
device copies and the shared arena. Determine which allocations overlap from
their owners and lifetimes. A buffer viewed by the CPU and device is one shared
allocation, and an owned conversion or copy is additional storage. A range
used directly for readback requires no additional device logits staging. Record
the active row count and distinguish retained layer taps and host return values.
No real checkpoint loads, physical device runs, or footprint claims. Fixed
synthetic shapes, no seeds or model bytes. Run in the locked default Cargo test
profile.

## Arena results

Run `cargo test --locked -p tetanus-cli --test layer_high_water -- --nocapture`.
The test enumerates public binding ranges without calling the layout's extent
schema. It reconciles each category once per backing range, verifies that
adjacent layers share only the expected residual-to-input edge for that value,
and walks the sorted union of buffers and guards to check complete coverage.

| Bytes | Untraced | Traced |
| --- | ---: | ---: |
| All-layer K and V caches | 344064 | 344064 |
| Layer 0 taps and residuals at 0, 13, 27 | 172032 | 184320 |
| Final normalization | 24576 | 24576 |
| Logits | 1823232 | 1823232 |
| Input, residual ping-pong and reusable block scratch | 552960 | 565248 |
| Alignment and guard bytes | 21520 | 22032 |
| Arena reservation | 2938384 | 2963472 |

A one-token case retains the three-position reservation. Charging only the
active logits span of 607,744 bytes would undercount the traced arena by
1,215,488 bytes. Both arms passed on the layout prototype at `7d336fe`.

## Allocation ownership outside the arena

For the first pinned case, Team 2's integration contract keeps one verified
resident host checkpoint vector. Its capacity is (R). Device-owned immutable
payload (I) is the sum of each distinct copied packed matrix and normalization
gain buffer, plus the embedding row zero buffer. Count physical packed spans
and actual storage identity, including a tied head's allocation once if it is
shared. Use the uploaded list to evaluate (I). The activation arena contributes
2,963,472 shared bytes independently of either sum. In particular, the arena has
no separate upload buffer or GPU logits readback allocation.

Once the encoder retires, direct host views of the shared arena leave its
reservation unchanged. Any owned output conversion, validation capture or
serialization buffer contributes its live allocation to host high-water
separately. One F32 logits row contains 607,744 useful bytes. This is the
host-visible payload even when read directly through a borrowed slice, and
becomes an added allocation only if copied. Use the active row shapes for
host tap payload and the actual return type for copies, including widening.
Diagnostic output and host staging are charged when their ownership overlaps
the resident vector. If an upload stage introduces a temporary copy (S),
record (R + S) during upload and (R + O) at readback for owned capture (O)
when the two lifetimes do not overlap. Add both only when they coexist.
Report (I), the shared arena, and the host stages separately.


### Pinned upload and readback budget

The [E02 directory reconciliation](../e02/results.md) for revision
`daeb8e2d528a760970442092f6bf1e55c3b659eb` accounts for the 28 layers'
seven packed matrices and four gains per layer, one packed embedding row,
the final gain and a separately stored output matrix. The immutable upload
plan copies exactly those payloads once. The E02 subtotal with logits is
1,101,458,560 bytes, made up of 205,750,272 attention bytes, 1,152 embedding
bytes, 639,959,040 feed-forward bytes, 495,616 normalization bytes, and
255,252,480 output projection bytes. The resident host vector has
1,282,439,264 logical bytes, including the rest of the checkpoint.

The planned arena upload uses a temporary 2,963,472-byte guard image. The
planned one-token readback owns four F32 rows of width 2,048 (three residuals
and final norm) and one logits row of width 151,936, or 640,512 bytes. It
serializes those rows directly. Other retained taps stay in the arena.
The temporary upload image is dropped before readback.

| Logical bytes | Arena upload | Readback |
| --- | ---: | ---: |
| Resident checkpoint vector | 1282439264 | 1282439264 |
| Temporary guard image | 2963472 | 0 |
| Owned F32 output rows | 0 | 640512 |
| Host-owned subtotal | 1285402736 | 1283079776 |
| Immutable device-owned payload | 1101458560 | 1101458560 |
| Shared arena | 2963472 | 2963472 |
| Total with shared arena charged once | 2389824768 | 2387501808 |

The upload column assumes all immutable buffers coexist with the guard image
and arena. It bounds the declared payload for that stage even if some immutable
copies are created later. These are planned logical sizes, excluding allocator
capacity, runtime and pipeline allocations, and serialization overhead. E02
establishes the static source payloads. This work does not verify the realized
upload order or measure physical footprint.

### Adapter source reconciliation

The [adapter reviewed at `13592eb`](https://github.com/thomasmmarshall/tetanus/blob/13592eba372c977f2d39884d32d27478945fcc78/crates/tetanus-cli/src/inspect/metal_zero/all_layers.rs) uploads the arena from a temporary guard image. The upload helper
allocates a tracked shared Metal buffer and copies the borrowed byte slice
synchronously. The temporary image's lifetime ends at that statement, before
the embedding upload and before any layer or output weight copies. The
adapter borrows the checkpoint from the [worker](https://github.com/thomasmmarshall/tetanus/blob/13592eba372c977f2d39884d32d27478945fcc78/crates/tetanus-cli/src/inspect/joined_zero.rs),
which keeps one verified source vector through the adapter call.

After successful command completion, readback borrows the full shared arena
and checks the guards, inactive tails and retained taps in place. It collects five owned F32
vectors directly from the active byte ranges. The vectors hold three residual
rows, final normalization, and logits. Their combined 640,512-byte payload
coexists with the arena and immutable buffers before the adapter returns.
The adapter returns the vectors to its caller. The worker retains the verified
checkpoint vector and formats the same five vectors directly into a buffered
writer after the adapter returns. It creates no second set of owned F32 rows.
The worker's checkpoint and output payload at this stage is 1,283,079,776
bytes, excluding the writer and any driver-retained resources.

| Logical bytes | Guard upload | Encoding | Completed readback |
| --- | ---: | ---: | ---: |
| Resident checkpoint vector | 1282439264 | 1282439264 | 1282439264 |
| Temporary guard image | 2963472 | 0 | 0 |
| Owned F32 output rows | 0 | 0 | 640512 |
| Immutable Metal-buffer payload | 0 | 1101458560 | 1101458560 |
| Shared arena | 2963472 | 2963472 | 2963472 |
| Total with shared arena charged once | 1288366208 | 2386861296 | 2387501808 |

The adapter's source-level high-water is 2,387,501,808 logical bytes at the
end of readback. The earlier 2,389,824,768-byte upload bound remains a
conservative planning figure. Descriptor and validation metadata, realized allocator capacity, driver and
pipeline allocations, serialization overhead, and physical footprint remain
outside the payload calculation.
