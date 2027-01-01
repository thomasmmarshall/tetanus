# E10 three-position sequence allocation ledger

## Protocol

The fixed-capacity arena and two immutable embedding uploads should have the
same logical reservation under each partition of the registered sequence
`[0, 42, 42]`. A bounded prefix guard may increase intermediate host payload.
The hypothesis is that releasing both the final guard and the adapter-owned
immutable handles before result allocation puts the explicit peak in encoding
or prefix validation. An immutable-retention control bounds the modeled
payload if those buffer objects outlive their local handles.

Use the existing three-position [arena reconciliation](all-layer-high-water.md)
and registered partitions `[3]`, `[1,1,1]`, `[1,2]` and `[2,1]`. Replay each
schedule with the same verified checkpoint payload, all immutable copies, and
one guarded arena. Treat the partitions as serial independent runs of the same
requested sequence, dropping each schedule's output and buffers before the
next. The checkpoint remains resident. The two distinct embedding rows are
uploaded once each and used without host concatenation. Compare guard upload,
encoding, prefix snapshot, final readback and response writing.

The snapshot copies only the written prefix of the retained ranges. Charge
one byte per copied byte. Derive its per-position extent from the full K/V,
retained taps and residuals, final normalization and logits. Its old and new
instances are mutually exclusive, as are the final snapshot and owned result
rows. Result vectors are four width-2048 F32 rows and one width-151936 F32 row
per position. Reject incomplete or unexpected partition geometry, mismatched
extents or sums, or disagreement with hand-calculated phase totals. Use a
planted overlap of the final snapshot and readback to test sensitivity to the
drop order. Stop at the first discrepancy.

Logical payload excludes descriptors, allocator and driver overhead, writer
buffers, and separately archived references. Fixed synthetic sizes, no RNG
or calibration, no checkpoint load or GPU execution. Run the targeted locked
Cargo test in the default test profile.

## Synthetic results

The 2,963,472-byte arena stays allocated for the complete three-position
schedule. The retained ranges total 2,376,192 bytes, or 792,064 bytes per
position. They include 344,064 cache bytes, 184,320 bytes of layer taps and
residuals, 24,576 bytes of final normalization, and 1,823,232 bytes of logits.
The immutable payload rises by 1,152 bytes to 1,101,459,712 for the two distinct
packed embedding rows. The final owned output payload is 1,921,536 bytes.

| Partition | Largest prefix payload | Encode or snapshot peak | Conservative readback | Planted overlap bound |
| --- | ---: | ---: | ---: | ---: |
| [3] | 0 | 2386862448 | 2388783984 | 2388783984 |
| [1,1,1] | 1584128 | 2388446576 | 2388783984 | 2390368112 |
| [1,2] | 792064 | 2387654512 | 2388783984 | 2389576048 |
| [2,1] | 1584128 | 2388446576 | 2388783984 | 2390368112 |

Arena upload peaks at 1,288,366,208 bytes with its temporary image. After the
adapter returns, writing retains 1,284,360,800 bytes of checkpoint and output
payload. The explicit final-readback phase holds the checkpoint, arena and
result vectors, totaling 1,287,324,272 bytes. Encoding or prefix validation is
the explicit high-water for each partition. The conservative readback column
keeps immutable payload live through result allocation to allow for Metal
command and autorelease retention. The planted bound also keeps the previous
snapshot live during readback, which adds its full payload in chunked cases.

Run `cargo test --locked -p tetanus-cli --test layer_high_water` to reproduce the
accounting. In the sequence adapter draft, the prefix helper reserves the
calculated byte extent before appending, and the sequence readback reserves the
full row extent before decoding. The callback verifies a taken snapshot before
creating any replacement. The inner execution scope returns only the arena,
so the adapter owns no immutable buffer handles when it collects the results.
Metal may retain underlying storage after those handles drop. Logical payload
and requested vector capacities do not measure actual allocation or footprint.
