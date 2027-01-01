#include <metal_stdlib>
using namespace metal;

constant uint vectors_per_row = 1024;

kernel void matrix_vector(
    device const float4 *matrix [[buffer(0)]],
    device const float4 *vector [[buffer(1)]],
    device float *output [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint lanes [[threads_per_simdgroup]]
) {
    float4 partial = 0.0f;
    for (uint i = lane; i < vectors_per_row; i += lanes) {
        partial = fma(matrix[row * vectors_per_row + i], vector[i], partial);
    }
    float sum = simd_sum(partial.x + partial.y + partial.z + partial.w);
    if (lane == 0) output[row] = sum;
}

kernel void stream_checksum(
    device const uint4 *matrix [[buffer(0)]],
    device uint *output [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint lanes [[threads_per_simdgroup]]
) {
    uint4 partial = 0;
    for (uint i = lane; i < vectors_per_row; i += lanes) {
        partial += matrix[row * vectors_per_row + i];
    }
    uint sum = simd_sum(partial.x + partial.y + partial.z + partial.w);
    if (lane == 0) output[row] = sum;
}

kernel void empty_dispatch() {}
