import hashlib
import json
import math
import unittest
from unittest.mock import patch

import attention_replay as replay
import block_sequence as sequence


SHAPES = {
    name: (4 if name in ("q_norm", "q_rope", "attention") else
           1 if name == "residual" else 2, 1)
    for name in sequence.SHAPES
}


def fixture():
    return {
        partition: {
            arm: {name: [0.0] * (3 * rows * cols) for name, (rows, cols) in SHAPES.items()}
            for arm in ("cpu", "metal")
        }
        for partition in sequence.PARTITIONS
    }


def serialized(trace):
    data = json.dumps(trace).encode()
    return data, {"trace_sha256": hashlib.sha256(data).hexdigest(), "parity": "Unchecked"}


@patch.dict(sequence.SHAPES, SHAPES)
class ReplayTests(unittest.TestCase):
    def test_causal_prefix_and_contiguous_gqa_groups(self):
        trace = fixture()
        for arms in trace.values():
            for taps in arms.values():
                taps["v"] = taps["v_cache"] = [2, -2, 0, 2, 64, 64]
                taps["attention"][:8] = [2, 2, -2, -2, 1, 1, 0, 0]
            metal = arms["metal"]
            metal["v"] = metal["v_cache"] = [4, -2, 0, 2, 64, 64]
            metal["attention"][:8] = [4, 4, -2, -2, 2, 2, 0, 0]
        positions = replay.replay(*serialized(trace))["positions"]
        for p, delta in enumerate((2, 1)):
            terms = positions[p]["components"]
            self.assertEqual(terms["stored_v"]["max_abs"], delta)
            self.assertAlmostEqual(terms["stored_v"]["rms"], delta / math.sqrt(2))
            self.assertEqual(terms["observed_delta"], terms["stored_v"])
            for name in ("stored_qk", "native_arithmetic_delta", "observed_minus_stored_v"):
                self.assertEqual(terms[name], {"max_abs": 0, "rms": 0})

    def test_symmetric_split_and_native_arithmetic(self):
        v, qk = replay.components([0.5, 0.5], [0.25, 0.75], [0, 4], [2, 8])
        self.assertEqual((v, qk), (3.25, 1.25))
        self.assertEqual(replay.components([0.25, 0.75], [0.5, 0.5], [2, 8], [0, 4]), (-v, -qk))

        trace = fixture()
        for arms in trace.values():
            for taps in arms.values():
                taps["v"] = taps["v_cache"] = [0, 0, 4, 4, 0, 0]
                taps["attention"][4:8] = [2] * 4
            metal = arms["metal"]
            metal["q_rope"][4:8] = [1] * 4
            metal["k_rope"] = metal["k_cache"] = [0, 0, 1, 1, 0, 0]
            metal["attention"][4:8] = [3] * 4
        terms = replay.replay(*serialized(trace))["positions"][1]["components"]
        expected = 4 / (1 + math.exp(-1)) - 2
        self.assertEqual(terms["stored_v"]["max_abs"], 0)
        self.assertAlmostEqual(terms["stored_qk"]["max_abs"], expected)
        self.assertAlmostEqual(terms["native_arithmetic_delta"]["max_abs"], 1 - expected)

    def test_rejects_digest_and_signed_zero_partition_drift(self):
        trace = fixture()
        data, receipt = serialized(trace)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            replay.replay(data + b" ", receipt)
        trace["1+2"]["cpu"]["attention"][0] = -0.0
        with self.assertRaisesRegex(ValueError, r"1\+2.cpu.attention\[0\]: F32 bits"):
            replay.replay(*serialized(trace))

    def test_rejects_invalid_same_source_cache_and_duplicate_keys(self):
        trace = fixture()
        for arms in trace.values():
            arms["metal"]["v_cache"][0] = 1.0
        with self.assertRaisesRegex(ValueError, "exact same-arm F16 rounding"):
            replay.replay(*serialized(trace))
        data = b'{"3": {}, "3": {}}'
        with self.assertRaisesRegex(ValueError, "duplicate trace key"):
            replay.replay(data, {"trace_sha256": hashlib.sha256(data).hexdigest(), "parity": "Unchecked"})


if __name__ == "__main__":
    unittest.main()
