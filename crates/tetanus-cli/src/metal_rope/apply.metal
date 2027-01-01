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

template<bool WriteKeyTap>
static void apply_rope_cache(
    device const float *q_norm,
    device const float *k_norm,
    device const float *value,
    device float *q_rope,
    device half *key_cache,
    device half *value_cache,
    device float *key_tap,
    constant RopeParams &p,
    uint index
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
        const float key_a = k_norm[a] * c - k_norm[b] * s;
        const float key_b = k_norm[a] * s + k_norm[b] * c;
        if (WriteKeyTap) {
            key_tap[a] = key_a;
            key_tap[b] = key_b;
        }
        key_cache[ca] = half(key_a);
        key_cache[cb] = half(key_b);
        value_cache[ca] = half(value[a]);
        value_cache[cb] = half(value[b]);
    }
}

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
    // The false specialization does not access the tap pointer or bind it.
    apply_rope_cache<false>(q_norm, k_norm, value, q_rope, key_cache, value_cache, q_rope, p, index);
}

kernel void qwen3_rope_cache_key_tap(
    device const float *q_norm [[buffer(0)]],
    device const float *k_norm [[buffer(1)]],
    device const float *value [[buffer(2)]],
    device float *q_rope [[buffer(3)]],
    device half *key_cache [[buffer(4)]],
    device half *value_cache [[buffer(5)]],
    constant RopeParams &p [[buffer(6)]],
    device float *key_tap [[buffer(7)]],
    uint index [[thread_position_in_grid]]
) {
    apply_rope_cache<true>(q_norm, k_norm, value, q_rope, key_cache, value_cache, key_tap, p, index);
}
