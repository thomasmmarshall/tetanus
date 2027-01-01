#include <metal_stdlib>
using namespace metal;

struct Params {
    uint width;
    uint input_stride;
    uint output_stride;
    float epsilon;
};

kernel void rms_norm(
    device const float *input [[buffer(0)]],
    device const float *gain [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant Params &params [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint lanes [[threads_per_simdgroup]]
) {
    device const float *x = input + row * params.input_stride;
    device float *y = output + row * params.output_stride;
    float lane_max = 0.0f;
    for (ulong column = lane; column < params.width; column += lanes) {
        lane_max = max(lane_max, fabs(x[column]));
    }

    // Work in powers of two so the reduction never squares large inputs or
    // needs to materialize the scale, which can exceed the FP32 range.
    int scale_exponent = 0;
    (void)frexp(max(simd_max(lane_max), sqrt(params.epsilon)), scale_exponent);
    float lane_sum = 0.0f;
    for (ulong column = lane; column < params.width; column += lanes) {
        const float scaled = ldexp(x[column], -scale_exponent);
        lane_sum = fma(scaled, scaled, lane_sum);
    }
    const float scaled_mean = simd_sum(lane_sum) / float(params.width);
    const float scaled_epsilon = ldexp(params.epsilon, -2 * scale_exponent);
    const float inverse_scaled_rms = rsqrt(scaled_mean + scaled_epsilon);

    for (ulong column = lane; column < params.width; column += lanes) {
        int x_exponent = 0;
        int gain_exponent = 0;
        const float x_fraction = frexp(x[column], x_exponent);
        const float gain_fraction = frexp(gain[column], gain_exponent);
        // Combine the exponents before rescaling so a small channel is not
        // rounded to zero before applying a large gain.
        y[column] = ldexp(
            (x_fraction * gain_fraction) * inverse_scaled_rms,
            x_exponent + gain_exponent - scale_exponent
        );
    }
}
