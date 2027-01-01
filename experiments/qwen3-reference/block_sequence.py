"""Release-gated CPU/Metal block-zero capture for four partitions of [0, 42, 42]."""
import struct

from block_zero import SHAPES, capture, check_cache, diagnostics, f32_row


TEST = "inspect::joined_zero::pinned_block_sequence"
PARTITIONS = ("3", "1+1+1", "1+2", "2+1")
TOKENS = (0, 42, 42)


def validate_partition(partition, trace):
    if not isinstance(trace, dict) or trace.keys() != {"cpu", "metal"}:
        raise ValueError(f"{partition}: expected exactly the cpu and metal trace arms")
    arms = {}
    for arm, taps in trace.items():
        label = f"{partition}.{arm}"
        if not isinstance(taps, dict) or taps.keys() != SHAPES.keys():
            raise ValueError(f"{label}: missing or unexpected sequence taps")
        arms[arm] = {
            name: f32_row(taps[name], len(TOKENS) * rows * cols, f"{label}.{name}")
            for name, (rows, cols) in SHAPES.items()
        }
        # Unlike the position-zero alias, the traced K is the actual rotated
        # source, so require exact zero signs for both caches.
        check_cache(label, arms[arm], "k_rope", "k_cache")
        check_cache(label, arms[arm], "v", "v_cache")
    return arms


def position_taps(taps, position):
    return {
        name: taps[name][position * rows * cols:(position + 1) * rows * cols]
        for name, (rows, cols) in SHAPES.items()
    }


def validated_baseline(trace):
    if not isinstance(trace, dict) or trace.keys() != set(PARTITIONS):
        raise ValueError(f"expected exactly the partitions {PARTITIONS}")
    baseline = validate_partition("3", trace["3"])
    for partition in PARTITIONS[1:]:
        candidate = validate_partition(partition, trace[partition])
        for arm, taps in candidate.items():
            for name, values in taps.items():
                for index, (a, b) in enumerate(zip(values, baseline[arm][name])):
                    if struct.pack("<f", a) != struct.pack("<f", b):
                        raise ValueError(f"{partition}.{arm}.{name}[{index}]: F32 bits differ from 3")
    return baseline


def compare(trace):
    baseline = validated_baseline(trace)
    return [
        diagnostics({arm: position_taps(taps, pos) for arm, taps in baseline.items()})
        for pos in range(len(TOKENS))
    ]


def main():
    capture(__doc__, TEST, "TETANUS_BLOCK_SEQUENCE",
            {"tokens": TOKENS, "positions": list(range(len(TOKENS))), "partitions": PARTITIONS},
            compare)


if __name__ == "__main__":
    main()
