// Included after matvec.metal. Keep the same row and buffer ABI as packed_q*K.
// Each lane accumulates eight unscaled products from a single scale group.
kernel void partial_q4k(
    device const uchar *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant DispatchShape &shape [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]]
) {
    device const uchar *row_bytes = weights + ulong(row) * shape.row_stride_bytes;
    if (width != 32) {
        packed_row_products<true, 1>(
            row_bytes, input, output + row, shape.blocks_per_row, 0, lane, width
        );
        return;
    }

    const uint group = lane / 4;
    const uint first_column = lane % 4;
    const uint shift = 4 * (group % 2);
    float sum = 0.0f;
    for (uint b = 0; b < shape.blocks_per_row; ++b) {
        device const uchar *block = row_bytes + ulong(b) * 144;
        device const uchar *codes = block + 16 + (group / 2) * 32;
        device const float *values = input + ulong(b) * 256 + group * 32;
        float dot = 0.0f;
        float input_sum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            const uint column = first_column + i * 4;
            const float x = values[column];
            const float code = float((codes[column] >> shift) & 15);
            dot = fma(code, x, dot);
            input_sum += x;
        }
        const uint low = block[8 + group];
        const uint scale = group < 4
            ? block[4 + group] & 63
            : (low & 15) | ((block[group] >> 6) << 4);
        const uint minimum = group < 4
            ? low & 63
            : (low >> 4) | ((block[4 + group] >> 6) << 4);
        const float scaled = (load_f16(block) * float(scale)) * dot;
        const float min_scale = load_f16(block + 2) * float(minimum);
        sum += fma(-min_scale, input_sum, scaled);
    }
    const float total = simd_sum(sum);
    if (lane == 0) {
        output[row] = total;
    }
}
