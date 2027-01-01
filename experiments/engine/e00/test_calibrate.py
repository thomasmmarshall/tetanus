import csv
import io
import unittest
from pathlib import Path

import calibrate


class Calibration(unittest.TestCase):
    def setUp(self):
        self.rows = [[*key, 999 if key[3] == "0" else 100, 0, 0, "normal", "ok"]
                     for key in calibrate.schedule()]

    def report(self):
        stream = io.StringIO()
        csv.writer(stream).writerows([calibrate.FIELDS, *self.rows])
        stream.seek(0)
        return calibrate.analyze(stream)

    def test_balance_and_warmups(self):
        self.assertEqual(len(self.rows), 240)
        for start in (0, 120):
            self.assertEqual(sum(r[2] == "A" for r in self.rows[start:start+120:12]), 5)
        for stats in self.report().values():
            self.assertEqual(stats["arm_means_ns"], [[100, 100]] * 10)
            self.assertEqual(stats["interval"], [1, 1])
            self.assertTrue(stats["ready"])

    def test_percentile_ranks(self):
        protocol = Path(__file__).with_name("protocol.md").read_text()
        self.assertIn("one-based ranks 250 and 9750", protocol)
        stats = calibrate.summarize([(102, 100), (98, 100)] * 5)
        low, high = stats["interval"]
        self.assertAlmostEqual(low, 0.9879, places=4)
        self.assertAlmostEqual(high, 1.0119, places=4)
        self.assertTrue(stats["resolved"])

    def test_bias_and_noise(self):
        for row in self.rows:
            if row[2] == "A" and row[3] != "0":
                row[4] = 120 if row[0] == "pp512" else (200 if int(row[1]) % 2 else 50)
        report = self.report()
        self.assertEqual(report["pp512"]["false_gain_blocks"], 10)
        self.assertFalse(report["pp512"]["ready"])
        self.assertFalse(report["tg128"]["resolved"])

    def test_warmup_swap_and_pressure(self):
        self.rows[0][6] = 3
        for row in self.rows[1:]:
            row[5:7] = [3, 3]
        self.rows[13][7] = "elevated"
        stats = self.report()["pp512"]
        self.assertEqual(stats["flags"][0]["swap_pages"], 3)
        self.assertEqual(stats["clean_blocks"], list(range(3, 11)))
        self.assertFalse(stats["ready"])

    def test_counter_reset(self):
        for boundary in (1, 6, 120):
            for row in self.rows[:boundary]:
                row[5:7] = [1000, 1000]
            with self.assertRaises(ValueError):
                self.report()

    def test_invalid_series(self):
        original = self.rows[0][:]
        for field, value in ((2, "X"), (4, 0), (5, 1), (7, "critical"), (8, "fallback")):
            self.rows[0] = original[:]
            self.rows[0][field] = value
            with self.assertRaises(ValueError):
                self.report()
        self.rows[0] = original
        self.rows.append(original)
        with self.assertRaises(ValueError):
            self.report()
        del self.rows[-2:]
        with self.assertRaises(ValueError):
            self.report()


if __name__ == "__main__":
    unittest.main()
