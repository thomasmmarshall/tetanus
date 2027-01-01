"""Local F64 causal-attention replay of the pinned block sequence trace."""
import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

from block_sequence import PARTITIONS, SHAPES, TOKENS, validated_baseline
from block_zero import unique_object


def weights(query, keys):
    scores = [math.fsum(q * k for q, k in zip(query, key)) / math.sqrt(len(query))
              for key in keys]
    maximum = max(scores)
    numerators = [math.exp(score - maximum) for score in scores]
    denominator = math.fsum(numerators)
    return [numerator / denominator for numerator in numerators]


def weighted_sum(coefficients, values):
    return math.fsum(coefficient * value for coefficient, value in zip(coefficients, values))


def components(cpu_weights, metal_weights, cpu_values, metal_values):
    mean_weights = [(cpu + metal) * 0.5 for cpu, metal in zip(cpu_weights, metal_weights)]
    delta_weights = [metal - cpu for cpu, metal in zip(cpu_weights, metal_weights)]
    mean_values = [(cpu + metal) * 0.5 for cpu, metal in zip(cpu_values, metal_values)]
    delta_values = [metal - cpu for cpu, metal in zip(cpu_values, metal_values)]
    return weighted_sum(mean_weights, delta_values), weighted_sum(delta_weights, mean_values)


def summarize(values):
    return {
        "max_abs": max(map(abs, values)),
        "rms": math.sqrt(math.fsum(value * value for value in values) / len(values)),
    }


def row(taps, name, position, head):
    heads, width = SHAPES[name]
    offset = (position * heads + head) * width
    return taps[name][offset:offset + width]


def head_inputs(taps, position, head, group_size):
    kv_head = head // group_size
    keys = [row(taps, "k_cache", index, kv_head) for index in range(position + 1)]
    values = [row(taps, "v_cache", index, kv_head) for index in range(position + 1)]
    return weights(row(taps, "q_rope", position, head), keys), values


def unequal_cache_cells(cpu, metal, name, position):
    return sum(
        struct.pack("<e", c) != struct.pack("<e", m)
        for head in range(SHAPES[name][0])
        for c, m in zip(row(cpu, name, position, head), row(metal, name, position, head))
    )


def compare_position(cpu, metal, position):
    q_heads, _ = SHAPES["q_rope"]
    kv_heads, _ = SHAPES["k_cache"]
    group_size = q_heads // kv_heads
    metrics = {name: [] for name in (
        "observed_delta", "stored_v", "stored_qk", "native_arithmetic_delta",
        "cpu_native_minus_replay", "metal_native_minus_replay", "observed_minus_stored_v",
    )}
    max_weight_delta = 0.0
    for head in range(q_heads):
        cw, cv = head_inputs(cpu, position, head, group_size)
        mw, mv = head_inputs(metal, position, head, group_size)
        max_weight_delta = max(max_weight_delta, *(abs(m - c) for c, m in zip(cw, mw)))
        for c, m, c_values, m_values in zip(
            row(cpu, "attention", position, head), row(metal, "attention", position, head),
            zip(*cv), zip(*mv),
        ):
            c_replay = weighted_sum(cw, c_values)
            m_replay = weighted_sum(mw, m_values)
            v_term, qk_term = components(cw, mw, c_values, m_values)
            observed = m - c
            metrics["observed_delta"].append(observed)
            metrics["stored_v"].append(v_term)
            metrics["stored_qk"].append(qk_term)
            metrics["native_arithmetic_delta"].append(observed - (m_replay - c_replay))
            metrics["cpu_native_minus_replay"].append(c - c_replay)
            metrics["metal_native_minus_replay"].append(m - m_replay)
            metrics["observed_minus_stored_v"].append(observed - v_term)
    return {
        "position": position,
        "token": TOKENS[position],
        "coordinates": len(metrics["observed_delta"]),
        "unequal_k_cache_bits": unequal_cache_cells(cpu, metal, "k_cache", position),
        "unequal_v_cache_bits": unequal_cache_cells(cpu, metal, "v_cache", position),
        "max_replay_weight_delta": max_weight_delta,
        "components": {name: summarize(values) for name, values in metrics.items()},
    }


def replay(trace_bytes, receipt):
    digest = hashlib.sha256(trace_bytes).hexdigest()
    if not isinstance(receipt, dict) or receipt.get("trace_sha256") != digest:
        raise ValueError("trace SHA-256 does not match the receipt")
    if receipt.get("parity") != "Unchecked":
        raise ValueError("expected Unchecked trace receipt")
    trace = json.loads(trace_bytes, object_pairs_hook=unique_object)
    arms = validated_baseline(trace)
    return {
        "parity": "Unchecked",
        "trace_sha256": digest,
        "checked_partitions": list(PARTITIONS),
        "positions": [
            compare_position(arms["cpu"], arms["metal"], position) for position in range(len(TOKENS))
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="existing local trace.json")
    parser.add_argument("receipt", type=Path, help="archived sequence-aggregates.json")
    args = parser.parse_args()
    try:
        receipt = json.loads(args.receipt.read_bytes(), object_pairs_hook=unique_object)
        result = replay(args.trace.read_bytes(), receipt)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Attention replay stopped. {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
