#include <metal_stdlib>
using namespace metal;

struct AttentionParams {
    uint query_heads;
    uint kv_heads;
    uint head_dim;
    uint query_start;
    float scale;
};

kernel void causal_attention(
    device const float *query [[buffer(0)]],
    device const half *key [[buffer(1)]],
    device const half *value [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant AttentionParams &params [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint width = 32;
    constexpr uint slots = 8;
    const uint dim = params.head_dim;
    const uint token = row / params.query_heads;
    const uint q_head = row % params.query_heads;
    const uint kv_head = q_head / (params.query_heads / params.kv_heads);
    const uint q_base = row * dim;
    const uint visible = params.query_start + token + 1;

    float q[slots] = {};
    float numerator[slots] = {};
    for (uint i = 0; i < slots; ++i) {
        const uint channel = lane + i * width;
        if (channel < dim) {
            q[i] = query[q_base + channel];
        }
    }

    float maximum = 0.0f;
    float normalizer = 0.0f;
    for (uint pos = 0; pos < visible; ++pos) {
        const uint kv_base = (pos * params.kv_heads + kv_head) * dim;
        float partial = 0.0f;
        for (uint i = 0; i < slots; ++i) {
            const uint channel = lane + i * width;
            if (channel < dim) {
                partial = fma(q[i], float(key[kv_base + channel]), partial);
            }
        }

        const float score = simd_sum(partial) * params.scale;
        const float next_maximum = pos == 0 ? score : max(maximum, score);
        const float retain = pos == 0 ? 0.0f : precise::exp(maximum - next_maximum);
        const float weight = precise::exp(score - next_maximum);
        maximum = next_maximum;
        normalizer = fma(normalizer, retain, weight);

        for (uint i = 0; i < slots; ++i) {
            const uint channel = lane + i * width;
            if (channel < dim) {
                numerator[i] = fma(numerator[i], retain, weight * float(value[kv_base + channel]));
            }
        }
    }

    for (uint i = 0; i < slots; ++i) {
        const uint channel = lane + i * width;
        if (channel < dim) {
            output[q_base + channel] = numerator[i] / normalizer;
        }
    }
}
