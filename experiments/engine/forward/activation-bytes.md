# Synthetic activation transport byte accounting

## Protocol

Hypothesis. A bounded tile with prompt-weighted channel summaries reduces consumer
payload for the registered 7 valid rows, even after widening F32 activations to
F64 summary values. Peak logical storage must be computed from live buffers
because reduction state can outweigh small captures.

Controls. One synthetic layer per case, widths 4 and 257, three prompts with
valid prefix lengths 1, 2 and 4 in four physical rows each. Compare padded full
capture, compact valid-only full capture, and a reduction consuming at most three
padded rows per tile. The padded capture is a negative control for moving invalid
rows. The valid-only capture reflects the engine's valid-row interface. All arms
yield the same prompt-weighted per-channel statistic. Numerical parity is checked
by the separate oracle and streaming controls.

Metrics. Compute useful activation bytes, actual logical value payload at the
producer/consumer boundary, metadata bytes, and peak live value and metadata
bytes for the declared buffer schedule. Full captures hold F32 rows, and the
stream emits one F64 channel vector. Count inactive capture slots and tile slack
where allocated. Count two F64 channel vectors while reducing. Finalization reuses
one of them. Use one byte per bool and an explicit eight-byte index for the
64-bit layout. Count an allocation once even when borrowed by another stage.
Exclude common inputs, weights and downstream projections, stack and container
headers, allocator capacity beyond the requested extent, and implicit hardware
copies or caches. These are logical storage and payload counts.

Stop on any mismatched hand-calculated fixture, arithmetic overflow, or invalid
prompt layout. Use a one-row control to check the small-capture crossover and
reject any blanket claim of storage savings. No model, profiling, timing or
hardware measurement. The registered shapes are fixed, with no RNG, calibration
or sealed data. Use Cargo's default test profile with the workspace lockfile.

For the isolated E10 block-zero post-SwiGLU width of 6144, also account for
one and three valid rows in a single unpadded prompt, with tiles of capacity
one and three respectively. Report a one-row run with a three-row allocation
as a capacity control. Exclude the simulated session scratch for all E10 rows.
These hypothetical captures do not establish that the integrated forward
exports either raw rows or summaries.

## Results

Run `cargo test --locked -p tetanus-engine --test activation_ledger -- --nocapture`
to check the hand-calculated counts and regenerate the component rows. The
[accounting source](../../../crates/tetanus-engine/tests/support/activation_ledger.rs)
uses checked arithmetic for element sizing, row counts and peak totals. Tests
cover malformed layouts and overflow at each stage where fixture extents can
overflow.

| Width | Arm | Useful F32 | Payload | Transport metadata | Capture or tile | Local metadata | Reduction state | Session scratch | Peak |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | Padded | 112 | 192 | 36 | 192 | 36 | 32 | 20 | 280 |
| 4 | Compact | 112 | 112 | 24 | 112 | 31 | 32 | 20 | 195 |
| 4 | Streamed | 112 | 32 | 0 | 48 | 27 | 64 | 20 | 159 |
| 257 | Padded | 7196 | 12336 | 36 | 12336 | 36 | 2056 | 1032 | 15460 |
| 257 | Compact | 7196 | 7196 | 24 | 7196 | 31 | 2056 | 1032 | 10315 |
| 257 | Streamed | 7196 | 2056 | 0 | 3084 | 27 | 4112 | 1032 | 8255 |

All entries are bytes. The full controls retain the entire F32 capture while
the oracle writes its F64 result with scalar working state. Local metadata
includes exclusive prompt ends in each arm, plus the padded or compact oracle
validity mask or the stream's tile mask. The compact control synthesizes its
all-true oracle mask locally. The stream consumes boundaries and mask locally
and emits the final summary only. Metadata is already accounted for in the
local live storage, so adding transport metadata again would double count it.
The stream width and the one-layer case are known on both sides. Peak is
capture or tile + local metadata + reduction state + session scratch.

| Width | Valid rows | Tile capacity | Compact payload | Streamed payload | Compact peak | Streamed peak |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6144 | 1 | 1 | 24576 | 49152 | 73737 | 122889 |
| 6144 | 1 | 3 | 24576 | 49152 | 73737 | 172043 |
| 6144 | 3 | 3 | 73728 | 49152 | 122891 | 172043 |

The width-6144 rows report peak without the toy session scratch. At one row
the F64 summary is twice the F32 activation payload. At three rows it saves one
F32 row of payload while peak rises by 49,152 bytes. The separate width-four
one-row control also increases peak and payload. Byte savings depend on the
actual row count, final result type and simultaneously live state.
