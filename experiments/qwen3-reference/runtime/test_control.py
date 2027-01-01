import math
import struct
import unittest

from control import metrics, rows


class ControlTests(unittest.TestCase):
    def test_binary_rows_and_validation(self):
        data = struct.pack("=4f", 1, 2, 3, 4)
        self.assertEqual(rows(data, 2, 2), [(1, 2), (3, 4)])
        for broken in [data[:-1], data + b"x", struct.pack("=4f", 1, 2, math.nan, 4)]:
            with self.assertRaises(ValueError):
                rows(broken, 2, 2)

    def test_rank_change_and_tie_policy(self):
        ref = [3, 3, 2, 1, 0, -1]
        result = metrics(ref, [3, 4, 2, 1, 0, 1])
        self.assertFalse(result["top1_match"])
        self.assertEqual(result["top5_overlap"], 4)
        self.assertEqual(result["max_abs"], 2)
        self.assertAlmostEqual(result["rms"], math.sqrt(5/6))
        self.assertEqual(result["control_margin"], 0)
        for broken in [ref[:-1], [math.inf] + ref[1:]]:
            with self.assertRaises(ValueError):
                metrics(ref, broken)


if __name__ == "__main__":
    unittest.main()
