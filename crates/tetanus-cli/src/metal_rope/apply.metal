#include <metal_stdlib>
using namespace metal;

struct RopeParams {
    uint position_start;
    uint pairs;
    uint query_heads;
    uint kv_heads;
    uint head_dim;
    float theta;
};

kernel void qwen3_rope_cache(
    device const float *q_norm [[buffer(0)]],
    device const float *k_norm [[buffer(1)]],
    device const float *value [[buffer(2)]],
    device float *q_rope [[buffer(3)]],
    device half *key_cache [[buffer(4)]],
    device half *value_cache [[buffer(5)]],
    constant RopeParams &p [[buffer(6)]],
    uint index [[thread_position_in_grid]]
) {
    if (index >= p.pairs) {
        return;
    }

    const uint half_dim = p.head_dim / 2;
    const uint heads = p.query_heads + p.kv_heads;
    const uint token = index / (half_dim * heads);
    const uint head = (index / half_dim) % heads;
    const uint channel = index % half_dim;
    const uint position = p.position_start + token;
    const float angle = float(position) * precise::pow(p.theta, -2.0f * float(channel) / float(p.head_dim));
    const float s = precise::sin(angle);
    const float c = precise::cos(angle);

    if (head < p.query_heads) {
        const uint a = (token * p.query_heads + head) * p.head_dim + channel;
        const uint b = a + half_dim;
        q_rope[a] = q_norm[a] * c - q_norm[b] * s;
        q_rope[b] = q_norm[a] * s + q_norm[b] * c;
    } else {
        const uint kv_head = head - p.query_heads;
        const uint a = (token * p.kv_heads + kv_head) * p.head_dim + channel;
        const uint b = a + half_dim;
        const uint ca = (position * p.kv_heads + kv_head) * p.head_dim + channel;
        const uint cb = ca + half_dim;
        key_cache[ca] = half(k_norm[a] * c - k_norm[b] * s);
        key_cache[cb] = half(k_norm[a] * s + k_norm[b] * c);
        value_cache[ca] = half(value[a]);
        value_cache[cb] = half(value[b]);
    }
}
