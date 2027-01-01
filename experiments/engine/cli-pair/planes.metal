static void planes(device const uchar *base, uint i, uint lane, thread float *values) {
    device const uchar *block=base+192*i;
    const float d = load_f16(base+6656+2*i);
    #pragma clang loop unroll(full)
    for (uint region = 0; region < 2; ++region) {
        const uint first = block[64 * region + lane];
        const uint second = block[64 * region + 32 + lane];
        const uint high = block[128 + 32 * region + lane];
        const uint4 low_codes = uint4(first, second, first >> 4, second >> 4) & 15;
        const uint4 high_codes = (uint4(high) >> uint4(0, 2, 4, 6)) & 3;
        const int4 codes = int4((high_codes << 4) | low_codes) - 32;
        device const uchar *scales = base+6144+16*i + 8 * region + lane / 16;
        const float4 scale = d * float4(as_type<char>(scales[0]), as_type<char>(scales[2]),
                                        as_type<char>(scales[4]), as_type<char>(scales[6]));
        const float4 weights = scale * float4(codes);
        values[4 * region] = weights.x;
        values[4 * region + 1] = weights.y;
        values[4 * region + 2] = weights.z;
        values[4 * region + 3] = weights.w;
    }
}

// This fixed head uses two SIMD groups per threadgroup and four rows per
// SIMD group. All rows reuse each lane's activation loads.
kernel void head_q6k(
    device const uchar *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant DispatchShape &shape [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = group * 8 + simd_group * 4;
    device const uchar *base = weights + ulong(row) * shape.row_stride_bytes;
    float4 sums = 0.0f;

    // Keep the serial Q6_K kernel's per-lane addition order. A direct
    // vector dot would permit a different reduction tree.
    for (uint block = 0; block < 8; ++block) {
        float first[8];
        float second[8], third[8], fourth[8];
        planes(base,block+0,lane,first);
        planes(base,block+8,lane,second);
        planes(base,block+16,lane,third);
        planes(base,block+24,lane,fourth);
        #pragma clang loop unroll(full)
        for (uint column_group = 0; column_group < 8; ++column_group) {
            const float activation = input[block * 256 + column_group * 32 + lane];
            sums += float4(first[column_group], second[column_group], third[column_group], fourth[column_group]) * activation;
        }
    }

    const float first_result = simd_sum(sums.x);
    const float second_result = simd_sum(sums.y);
    const float third_result = simd_sum(sums.z);
    const float fourth_result = simd_sum(sums.w);
    if (lane == 0) {
        output[row] = first_result;
        output[row + 1] = second_result;
        output[row + 2] = third_result;
        output[row + 3] = fourth_result;
    }
}
