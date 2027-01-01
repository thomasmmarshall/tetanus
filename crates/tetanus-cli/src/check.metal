#include <metal_stdlib>
using namespace metal;

kernel void check(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = (i + 1) * (i + 1);
}
