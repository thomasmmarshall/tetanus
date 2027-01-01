# One Qwen3 block at position zero

**Offline setup.** Test whether the existing encoders can share a disjoint, checked layout for a single synthetic token. There is no model binding, execution grant, numerical acceptance or timing in this change.

[Host layout](../../crates/tetanus-cli/tests/support/synthetic_block.rs) · [Encoder](../../crates/tetanus-cli/tests/support/synthetic_block_metal.rs) · [Analytical CPU values](../../crates/tetanus-cli/tests/support/block_oracle.rs) · [Tests](../../crates/tetanus-cli/tests/synthetic_block.rs)

## Host contract

Use 2,048 input channels, 16 query heads and eight KV heads of width 128, and 6,144 MLP channels. Count steps from zero in the fixture's fixed schedule. Input i is ((i mod 31) − 15)/16. Gain i at step s is 1 + ((i + s) mod 5)/16. Use FP32 epsilon 1e−6. Each Q4_K matrix row r has one nonzero coefficient (1 + ((r + s) mod 7))/8 at column (17r + 37s) mod K. Store a binary16 block scale of 1/8, unit subscale at that group, one nonzero code and zero minima.

The oracle computes sparse products directly in FP64 without decoding weights or traversing the Metal schedule. At absolute position zero RoPE is the identity. For the cache, round the oracle through FP32 to nearest-even binary16, then widen the stored values. Each query head h sees only one position and therefore returns V from KV head floor(h/2). The first residual adds the attention projection to the original input. Normalize again, multiply SiLU(gate) by up, project down and add the first residual.

The nine row-major views in `TAPS` retain Q/K norms, rotated Q, stored K and V, attention, post-attention residual, post-SwiGLU and final block residual. Offsets and lengths from `span` are bytes. Cache views use little-endian binary16. Other views use little-endian FP32. CPU values describe the mathematical fixture and may differ from FP32 device intermediates before cache rounding. No integration tolerance is inferred.

## Command boundary

For any separately authorized execution, initialize a tracked buffer at offset zero with the entire `BlockFixture::bytes()` image. Call `BlockPipelines::encode` on one serial encoder on the same device. The caller discards the entire command on an encoding failure. The caller owns submission and must hold resources and backing through successful completion before reading or reusing storage, including on cancellation. Every tensor has a dedicated 256-byte-aligned span. There is no scratch reuse. The closed layout assumes exactly this schedule.

Run `cargo test --locked -p tetanus-cli --test synthetic_block` for portable checks. Require every packed row to match its analytical coordinate and coefficient. Check distinct nonzero KV heads, nonoverlap, full extents and sentinel gaps. Use mock writes to exercise the readback guard. Reject nonfinite or missing outputs, short spans, changed inputs or guards, position-zero Q differences and incorrect attention routing. Numeric equality permits either sign of zero. A structural pass alone cannot establish the numerical contents of a block. Stop on the first failed control. No seeds or reserved data are involved.

[Prior work](../../docs/prior-art.md#synthetic-metal-block-composition--2027-01-01)
