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

// At width 32, each lane owns one column from each of the eight groups.
// Read the shared code bytes once per lane and keep the original group order.
static void q4k_lane_weights(device const uchar *block, uint lane, thread float *values) {
    const float d = load_f16(block);
    const float dmin = load_f16(block + 2);
    const uint4 scales = uint4(block[4], block[5], block[6], block[7]);
    const uint4 minima = uint4(block[8], block[9], block[10], block[11]);
    const uint4 tails = uint4(block[12], block[13], block[14], block[15]);
    const uint4 codes = uint4(block[16 + lane], block[48 + lane],
                              block[80 + lane], block[112 + lane]);
    const float4 d0 = d * float4(scales & 63);
    const float4 m0 = dmin * float4(minima & 63);
    const float4 d1 = d * float4((tails & 15) | ((scales >> 6) << 4));
    const float4 m1 = dmin * float4((tails >> 4) | ((minima >> 6) << 4));
    const float4 low = float4(codes & 15);
    const float4 high = float4(codes >> 4);
    const float4 first = d0 * float4(low.x, high.x, low.y, high.y) - m0;
    const float4 last = d1 * float4(low.z, high.z, low.w, high.w) - m1;
    values[0] = first.x;
    values[1] = first.y;
    values[2] = first.z;
    values[3] = first.w;
    values[4] = last.x;
    values[5] = last.y;
    values[6] = last.z;
    values[7] = last.w;
}

static void q6k_lane_weights(device const uchar *block, uint lane, thread float *values) {
    const float d = load_f16(block + 208);
    #pragma clang loop unroll(full)
    for (uint region = 0; region < 2; ++region) {
        const uint first = block[64 * region + lane];
        const uint second = block[64 * region + 32 + lane];
        const uint high = block[128 + 32 * region + lane];
        const uint4 low_codes = uint4(first, second, first >> 4, second >> 4) & 15;
        const uint4 high_codes = (uint4(high) >> uint4(0, 2, 4, 6)) & 3;
        const int4 codes = int4((high_codes << 4) | low_codes) - 32;
        device const uchar *scales = block + 192 + 8 * region + lane / 16;
        const float4 scale = d * float4(as_type<char>(scales[0]), as_type<char>(scales[2]),
                                        as_type<char>(scales[4]), as_type<char>(scales[6]));
        const float4 weights = scale * float4(codes);
        values[4 * region] = weights.x;
        values[4 * region + 1] = weights.y;
        values[4 * region + 2] = weights.z;
        values[4 * region + 3] = weights.w;
    }
}

template<bool Q4K, uint Tokens>
static void packed_row_products(
    device const uchar *row_bytes,
    device const float *input,
    device float *output,
    uint blocks_per_row,
    uint output_stride,
    uint lane,
    uint width
) {
    const uint columns = blocks_per_row * 256;
    float sums[Tokens] = {};
    for (uint b = 0; b < blocks_per_row; ++b) {
        device const uchar *block = row_bytes + ulong(b) * (Q4K ? 144 : 210);
        if (width == 32) {
            float weights[8];
            if (Q4K) {
                q4k_lane_weights(block, lane, weights);
            } else {
                q6k_lane_weights(block, lane, weights);
            }
            #pragma clang loop unroll(full)
            for (uint group = 0; group < 8; ++group) {
                const uint i = b * 256 + group * 32 + lane;
                #pragma clang loop unroll(full)
                for (uint token = 0; token < Tokens; ++token) {
                    sums[token] += weights[group] * input[ulong(token) * columns + i];
                }
            }
        } else {
            const float d = load_f16(block + (Q4K ? 0 : 208));
            const float dmin = Q4K ? load_f16(block + 2) : 0.0f;
            for (uint i = lane; i < 256; i += width) {
                const float weight = Q4K ? q4k_weight(block, i, d, dmin) : q6k_weight(block, i, d);
                #pragma clang loop unroll(full)
                for (uint token = 0; token < Tokens; ++token) {
                    sums[token] += weight * input[ulong(token) * columns + b * 256 + i];
                }
            }
        }
    }
    for (uint token = 0; token < Tokens; ++token) {
        const float total = simd_sum(sums[token]);
        if (lane == 0) {
            output[ulong(token) * output_stride] = total;
        }
    }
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
    packed_row_products<true, 1>(
        row_bytes, input, output + row, shape.blocks_per_row, 0, lane, width
    );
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
    packed_row_products<false, 1>(
        row_bytes, input, output + row, shape.blocks_per_row, 0, lane, width
    );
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

// Share each loaded activation across two output rows without a barrier.
template<bool Q4K>
static void paired_prompt(device const uchar *weights, device const float *input,
                          device float *output, constant PromptDispatchShape &shape,
                          uint row, uint lane) {
    float2 sums[4] = {};
    for (uint b=0; b<shape.blocks_per_row; ++b) {
        device const uchar *a = weights + ulong(row)*shape.row_stride_bytes + b*(Q4K ? 144 : 210);
        device const uchar *z = a + shape.row_stride_bytes;
        float x[8], y[8];
        if (Q4K) {
            q4k_lane_weights(a,lane,x);
            q4k_lane_weights(z,lane,y);
        } else {
            q6k_lane_weights(a,lane,x);
            q6k_lane_weights(z,lane,y);
        }
        #pragma clang loop unroll(full)
        for (uint k=0;k<8;k++) {
            const float2 w = float2(x[k],y[k]);
            #pragma clang loop unroll(full)
            for (uint t=0;t<4;t++) {
                sums[t] += w * input[(ulong(t)*shape.blocks_per_row+b)*256+k*32+lane];
            }
        }
    }
    for (uint t=0;t<4;t++) {
        const float left = simd_sum(sums[t].x);
        const float right = simd_sum(sums[t].y);
        if (lane==0) {
            output[ulong(t)*shape.rows+row] = left;
            output[ulong(t)*shape.rows+row+1] = right;
        }
    }
}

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

    if (shape.reserved == 1) {
        paired_prompt<Q4K>(weights, tile_input, output + ulong(token_start)*shape.rows, shape, group.x*2, lane);
        return;
    }
    device float *tile_output = output + ulong(token_start) * shape.rows + group.x;
    switch (live_tokens) {
        case 1:
            packed_row_products<Q4K, 1>(row_bytes, tile_input, tile_output, shape.blocks_per_row, shape.rows, lane, width);
            break;
        case 2:
            packed_row_products<Q4K, 2>(row_bytes, tile_input, tile_output, shape.blocks_per_row, shape.rows, lane, width);
            break;
        case 3:
            packed_row_products<Q4K, 3>(row_bytes, tile_input, tile_output, shape.blocks_per_row, shape.rows, lane, width);
            break;
        case 4:
            packed_row_products<Q4K, 4>(row_bytes, tile_input, tile_output, shape.blocks_per_row, shape.rows, lane, width);
            break;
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
