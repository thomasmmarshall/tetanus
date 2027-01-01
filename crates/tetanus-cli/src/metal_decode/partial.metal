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

// Both rows use the same activation group, including its minimum correction.
kernel void paired_q4k(
    device const uchar *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant DispatchShape &shape [[buffer(3)]],
    uint pair [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint group = lane / 4;
    const uint shift = 4 * (group % 2);
    float2 sum = 0.0f;
    for (uint b = 0; b < shape.blocks_per_row; ++b) {
        device const uchar *a = weights + ulong(2*pair)*shape.row_stride_bytes + ulong(b)*144;
        device const uchar *z = a + shape.row_stride_bytes;
        float2 dot = 0.0f;
        float input_sum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            const uint column = lane % 4 + i * 4;
            const float x = input[ulong(b)*256 + group*32 + column];
            const uint ix = 16 + (group/2)*32 + column;
            const uint2 codes = (uint2(a[ix],z[ix]) >> shift) & 15;
            dot = fma(float2(codes),float2(x),dot);
            input_sum += x;
        }
        const uint2 low = uint2(a[8+group],z[8+group]);
        const uint2 high = uint2(a[4+group],z[4+group]);
        const uint2 scale = group < 4 ? high & 63
            : (low & 15) | ((uint2(a[group],z[group]) >> 6) << 4);
        const uint2 minimum = group < 4 ? low & 63 : (low >> 4) | ((high >> 6) << 4);
        const float2 d = float2(load_f16(a),load_f16(z));
        const float2 m = float2(load_f16(a+2),load_f16(z+2));
        sum += fma(-m * float2(minimum),float2(input_sum),(d*float2(scale))*dot);
    }
    float x = simd_sum(sum.x);
    float y = simd_sum(sum.y);
    if (!lane) {
        output[2*pair] = x;
        output[2*pair+1] = y;
    }
}
