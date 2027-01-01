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
    device const uchar *first_row = weights + ulong(row) * shape.row_stride_bytes;
    device const uchar *second_row = first_row + shape.row_stride_bytes;
    float4 sums = 0.0f;

    // Keep the serial Q6_K kernel's per-lane addition order. A direct
    // vector dot would permit a different reduction tree.
    for (uint block = 0; block < 8; ++block) {
        float first[8];
        float second[8], third[8], fourth[8];
        q6k_lane_weights(first_row + block * 210, lane, first);
        q6k_lane_weights(second_row + block * 210, lane, second);
        q6k_lane_weights(second_row + 1680 + block * 210, lane, third);
        q6k_lane_weights(second_row + 3360 + block * 210, lane, fourth);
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
