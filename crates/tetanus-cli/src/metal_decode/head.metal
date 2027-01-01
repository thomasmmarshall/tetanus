// This fixed head uses two SIMD groups per threadgroup and two rows per
// SIMD group. Both rows reuse each lane's activation loads.
kernel void head_q6k(
    device const uchar *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant DispatchShape &shape [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = group * 4 + simd_group * 2;
    device const uchar *first_row = weights + ulong(row) * shape.row_stride_bytes;
    device const uchar *second_row = first_row + shape.row_stride_bytes;
    float2 sums = 0.0f;

    // Keep the serial Q6_K kernel's per-lane addition order. A direct
    // vector dot would permit a different reduction tree.
    for (uint block = 0; block < 8; ++block) {
        float first[8];
        float second[8];
        q6k_lane_weights(first_row + block * 210, lane, first);
        q6k_lane_weights(second_row + block * 210, lane, second);
        #pragma clang loop unroll(full)
        for (uint column_group = 0; column_group < 8; ++column_group) {
            const float activation = input[block * 256 + column_group * 32 + lane];
            sums += float2(first[column_group], second[column_group]) * activation;
        }
    }

    const float first_result = simd_sum(sums.x);
    const float second_result = simd_sum(sums.y);
    if (lane == 0) {
        output[row] = first_result;
        output[row + 1] = second_result;
    }
}
