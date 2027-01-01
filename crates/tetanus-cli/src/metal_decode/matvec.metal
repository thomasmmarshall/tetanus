#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

struct DispatchShape {
    ulong row_stride_bytes;
    uint blocks_per_row;
    uint reserved;
};

static float load_f16(device const uchar *bytes) {
    const ushort bits = ushort(uint(bytes[0]) | (uint(bytes[1]) << 8));
    return float(as_type<half>(bits));
}

static float q4k_weight(device const uchar *block, uint index, float d, float dmin) {
    const uint group = index / 32;
    uint scale;
    uint minimum;
    if (group < 4) {
        scale = block[4 + group] & 63;
        minimum = block[8 + group] & 63;
    } else {
        const uint low = block[8 + group];
        scale = (low & 15) | ((block[group] >> 6) << 4);
        minimum = (low >> 4) | ((block[4 + group] >> 6) << 4);
    }
    const uint packed = block[16 + (group / 2) * 32 + index % 32];
    const uint code = (packed >> (4 * (group % 2))) & 15;
    return (d * float(scale)) * float(code) - dmin * float(minimum);
}

static float q6k_weight(device const uchar *block, uint index, float d) {
    const uint region = index / 128;
    const uint group = (index % 128) / 32;
    const uint lane = index % 32;
    const uint low_byte = block[64 * region + (group % 2) * 32 + lane];
    const uint high_byte = block[128 + 32 * region + lane];
    const uint low = (low_byte >> (4 * (group / 2))) & 15;
    const uint high = (high_byte >> (2 * group)) & 3;
    const int code = int((high << 4) | low) - 32;
    const int scale = int(as_type<char>(block[192 + index / 16]));
    return (d * float(scale)) * float(code);
}

kernel void packed_q4k(
    device const uchar *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant DispatchShape &shape [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]]
) {
    device const uchar *row_bytes = weights + ulong(row) * shape.row_stride_bytes;
    float sum = 0.0f;
    for (uint b = 0; b < shape.blocks_per_row; ++b) {
        device const uchar *block = row_bytes + ulong(b) * 144;
        const float d = load_f16(block);
        const float dmin = load_f16(block + 2);
        for (uint i = lane; i < 256; i += width) {
            sum += q4k_weight(block, i, d, dmin) * input[b * 256 + i];
        }
    }
    const float total = simd_sum(sum);
    if (lane == 0) {
        output[row] = total;
    }
}

kernel void packed_q6k(
    device const uchar *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant DispatchShape &shape [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]]
) {
    device const uchar *row_bytes = weights + ulong(row) * shape.row_stride_bytes;
    float sum = 0.0f;
    for (uint b = 0; b < shape.blocks_per_row; ++b) {
        device const uchar *block = row_bytes + ulong(b) * 210;
        const float d = load_f16(block + 208);
        for (uint i = lane; i < 256; i += width) {
            sum += q6k_weight(block, i, d) * input[b * 256 + i];
        }
    }
    const float total = simd_sum(sum);
    if (lane == 0) {
        output[row] = total;
    }
}

kernel void embedding_q4k(
    device const uchar *weights [[buffer(0)]],
    device float *output [[buffer(1)]],
    uint block_index [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]]
) {
    device const uchar *block = weights + ulong(block_index) * 144;
    const float d = load_f16(block);
    const float dmin = load_f16(block + 2);
    for (uint i = lane; i < 256; i += width) {
        output[block_index * 256 + i] = q4k_weight(block, i, d, dmin);
    }
}

kernel void embedding_q6k(
    device const uchar *weights [[buffer(0)]],
    device float *output [[buffer(1)]],
    uint block_index [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]]
) {
    device const uchar *block = weights + ulong(block_index) * 210;
    const float d = load_f16(block + 208);
    for (uint i = lane; i < 256; i += width) {
        output[block_index * 256 + i] = q6k_weight(block, i, d);
    }
}

struct PromptDispatchShape {
    ulong row_stride_bytes;
    uint blocks_per_row;
    uint rows;
    uint tokens;
    uint reserved;
};

template<bool Q4K>
static void packed_prompt_tile(
    device const uchar *weights,
    device const float *input,
    device float *output,
    constant PromptDispatchShape &shape,
    uint2 group,
    uint lane,
    uint width
) {
    constexpr uint tile_tokens = 4;
    const uint token_start = group.y * tile_tokens;
    const uint live_tokens = min(tile_tokens, shape.tokens - token_start);
    const uint columns = shape.blocks_per_row * 256;
    device const uchar *row_bytes = weights + ulong(group.x) * shape.row_stride_bytes;
    device const float *tile_input = input + ulong(token_start) * columns;

    float sums[tile_tokens] = {};
    for (uint b = 0; b < shape.blocks_per_row; ++b) {
        device const uchar *block = row_bytes + ulong(b) * (Q4K ? 144 : 210);
        const float d = load_f16(block + (Q4K ? 0 : 208));
        const float dmin = Q4K ? load_f16(block + 2) : 0.0f;
        for (uint i = lane; i < 256; i += width) {
            const float weight = Q4K ? q4k_weight(block, i, d, dmin) : q6k_weight(block, i, d);
            for (uint token = 0; token < live_tokens; ++token) {
                sums[token] += weight * tile_input[ulong(token) * columns + b * 256 + i];
            }
        }
    }

    for (uint token = 0; token < live_tokens; ++token) {
        const float total = simd_sum(sums[token]);
        if (lane == 0) {
            output[ulong(token_start + token) * shape.rows + group.x] = total;
        }
    }
}

kernel void packed_prompt_q4k_tile(
    device const uchar *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant PromptDispatchShape &shape [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]]
) {
    packed_prompt_tile<true>(weights, input, output, shape, group, lane, width);
}

kernel void packed_prompt_q6k_tile(
    device const uchar *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant PromptDispatchShape &shape [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]]
) {
    packed_prompt_tile<false>(weights, input, output, shape, group, lane, width);
}
