import unittest
from unittest.mock import patch

import block_sequence as sequence


def fixture():
    return {
        partition: {
            arm: {name: [0.0] * (3 * rows * cols)
                  for name, (rows, cols) in sequence.SHAPES.items()}
            for arm in ("cpu", "metal")
        }
        for partition in sequence.PARTITIONS
    }


class SequenceTests(unittest.TestCase):
    def test_partition_bits_and_cross_arm_diagnostics_are_distinct(self):
        trace = fixture()
        for arms in trace.values():
            arms["metal"]["attention"][2048 + 129] = -2.0
            arms["cpu"]["residual"][-1] = 0.25
        reports = sequence.compare(trace)
        self.assertEqual([len(report) for report in reports], [9, 9, 9])
        self.assertEqual(reports[0]["attention"]["max_abs"], 0)
        self.assertEqual(reports[1]["attention"]["first_difference"], (1, 1))
        self.assertEqual(reports[2]["residual"]["worst"], (0, 2047))
        trace["2+1"]["metal"]["attention"][-1] = -0.0
        with self.assertRaisesRegex(ValueError, r"metal.attention\[6143\]: F32 bits"):
            sequence.compare(trace)

    # Exercise malformed partitions on tiny rows to keep hook costs low.
    @patch.object(sequence, "SHAPES", dict.fromkeys(sequence.SHAPES, (1, 2)))
    def test_cpu_partition_drift(self):
        trace = fixture()
        trace["1+1+1"]["cpu"]["q_norm"][-1] = 1e-20
        with self.assertRaisesRegex(ValueError, "cpu.q_norm.*F32 bits"):
            sequence.compare(trace)

    @patch.object(sequence, "SHAPES", dict.fromkeys(sequence.SHAPES, (1, 2)))
    def test_same_source_caches_even_when_all_schedules_agree(self):
        for arm, source, stored in (("cpu", "v", "v_cache"), ("metal", "k_rope", "k_cache")):
            trace = fixture()
            for arms in trace.values():
                arms[arm][source][-1] = -0.0
            with self.assertRaisesRegex(ValueError, stored + ".*exact same-arm"):
                sequence.compare(trace)

    @patch.object(sequence, "SHAPES", dict.fromkeys(sequence.SHAPES, (1, 2)))
    def test_schema_and_finiteness(self):
        for mutate in (
            lambda data: data.pop("1+2"),
            lambda data: data.update(extra={}),
            lambda data: data["3"].pop("cpu"),
            lambda data: data["3"]["metal"].pop("k_rope"),
            lambda data: data["3"]["cpu"]["v"].pop(),
            lambda data: data["3"]["cpu"]["residual"].__setitem__(-1, float("nan")),
        ):
            trace = fixture()
            mutate(trace)
            with self.assertRaises(ValueError):
                sequence.compare(trace)

    def test_uses_shared_gated_capture(self):
        with patch.object(sequence, "capture") as capture:
            sequence.main()
        capture.assert_called_once_with(
            sequence.__doc__, "inspect::joined_zero::pinned_block_sequence",
            "TETANUS_BLOCK_SEQUENCE",
            {"tokens": (0, 42, 42), "positions": [0, 1, 2],
             "partitions": ("3", "1+1+1", "1+2", "2+1")},
            sequence.compare,
        )


if __name__ == "__main__":
    unittest.main()
