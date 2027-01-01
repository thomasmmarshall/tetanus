# E06 scalar row decoding

**Hypothesis.** A checked packed view can decode one row to F32 with exact agreement on representable synthetic values. Compare the result against manually specified F32 bit patterns and expected K-quant values. Require bit equality for the F32 fixture and zero absolute error for the quantized fixtures. Require invalid row indices and destination sizes to fail before modifying the destination. Stop on the first disagreement.

The controls use little-endian F32, two Q4_K blocks at a nonzero offset, and a Q6_K block with distinct low and high bit planes in both halves. Q4_K uses `(d × scale) × code − dmin × minimum` with unsigned scale and minimum coefficients. Q6_K uses `(d × signed_scale) × (code − 32)`. The fixture includes both signs of scale and exercises upper coefficient bits, grouping, block boundaries and a padded file stride. All three exact fixtures passed. The existing CPU oracle remains independent.

The API writes a single row into a caller-owned F32 slice. There is no calibration, sealed evaluation, model read, seed or timing. Whole-token parity and real-file block validation remain open.
