#include <metal_stdlib>
using namespace metal;

kernel void residual_add(
    device const float *skip [[buffer(0)]],
    device const float *delta [[buffer(1)]],
    device float *out [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    out[i] = skip[i] + delta[i];
}

kernel void swiglu(
    device const float *gate [[buffer(0)]],
    device const float *up [[buffer(1)]],
    device float *out [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    const float x = gate[i];
    if (x >= 0.0f) {
        out[i] = (x / (1.0f + precise::exp(-x))) * up[i];
    } else {
        // Preserve small contributions from large up values when exp(-x)
        // would overflow. Both products share one exponential.
        const float e = precise::exp(0.5f * x);
        out[i] = ((x * e) * (up[i] * e)) / (1.0f + e * e);
    }
}
