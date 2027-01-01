#include <metal_stdlib>
using namespace metal;

// The host launches one SIMD group per row. The byte stream has no struct
// alignment between groups. Read the FP16 scale as two little-endian bytes.
kernel void ternary_packed(
    device const uchar *weights [[buffer(0)]],
    device const half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant uint *shape [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint lanes [[threads_per_simdgroup]]
) {
    const uint columns = shape[0];
    const uint group_width = shape[1];
    const uint code_bytes = group_width / 4;
    const uint groups = (columns + group_width - 1) / group_width;
    float partial = 0;
    for (uint group = 0; group < groups; ++group) {
        const uint base = (row * groups + group) * (code_bytes + 2);
        const uint offset = base + code_bytes;
        const ushort bits = ushort(weights[offset]) | (ushort(weights[offset + 1]) << 8);
        const float scale = float(as_type<half>(bits));
        for (uint b = lane; b < code_bytes; b += lanes) {
            const uint codes = weights[base + b];
            const uint first = group * group_width + 4 * b;
            for (uint i = 0; i < 4 && first + i < columns; ++i) {
                const uint code = (codes >> (2 * i)) & 3u;
                // 11 is rejected before upload.
                const float sign = float(code & 1u) - float(code >> 1);
                partial += sign * scale * float(input[first + i]);
            }
        }
    }
    const float total = simd_sum(partial);
    if (lane == 0) output[row] = total;
}

// Independently materialised weights, no code or scale indexing.
kernel void ternary_expanded(
    device const half *weights [[buffer(0)]],
    device const half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant uint *shape [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint lanes [[threads_per_simdgroup]]
) {
    const uint columns = shape[0];
    float partial = 0;
    for (uint col = lane; col < columns; col += lanes) {
        partial += float(weights[row * columns + col]) * float(input[col]);
    }
    const float total = simd_sum(partial);
    if (lane == 0) output[row] = total;
}
