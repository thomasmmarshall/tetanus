#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

kernel void materialized_matvec(
    device const float *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant uint &columns [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]]
) {
    float sum = 0.0f;
    for (uint column = 0; column < columns; ++column) {
        sum += weights[row * columns + column] * input[column];
    }
    output[row] = sum;
}
