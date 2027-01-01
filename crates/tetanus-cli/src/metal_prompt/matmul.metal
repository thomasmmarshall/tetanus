#include <metal_stdlib>
using namespace metal;

enum { tile = 16 };

struct Shape {
    uint tokens;
    uint rows;
    uint inputs;
    uint activation_stride;
    uint weight_stride;
    uint output_stride;
};

kernel void prompt_tiled(
    device const float *activations [[buffer(0)]],
    device const float *weights [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant Shape &shape [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 lane [[thread_position_in_threadgroup]]
) {
    threadgroup float a_tile[tile][tile];
    threadgroup float w_tile[tile][tile];
    const uint token = group.y * tile + lane.y;
    const uint row = group.x * tile + lane.x;
    const uint weight_row = group.x * tile + lane.y;
    float sum = 0.0f;

    for (uint tile_id = 0; tile_id < (shape.inputs - 1) / tile + 1; ++tile_id) {
        const uint k = tile_id * tile + lane.x;
        a_tile[lane.y][lane.x] = token < shape.tokens && k < shape.inputs
            ? activations[token * shape.activation_stride + k] : 0.0f;
        w_tile[lane.y][lane.x] = weight_row < shape.rows && k < shape.inputs
            ? weights[weight_row * shape.weight_stride + k] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < tile; ++i) {
            sum = fma(a_tile[lane.y][i], w_tile[lane.x][i], sum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (token < shape.tokens && row < shape.rows) {
        output[token * shape.output_stride + row] = sum;
    }
}

kernel void prompt_scalar(
    device const float *activations [[buffer(0)]],
    device const float *weights [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant Shape &shape [[buffer(3)]],
    uint2 position [[thread_position_in_grid]]
) {
    const uint token = position.y;
    const uint row = position.x;
    if (token >= shape.tokens || row >= shape.rows) {
        return;
    }
    float sum = 0.0f;
    for (uint k = 0; k < shape.inputs; ++k) {
        sum = fma(
            activations[token * shape.activation_stride + k],
            weights[row * shape.weight_stride + k],
            sum
        );
    }
    output[token * shape.output_stride + row] = sum;
}
