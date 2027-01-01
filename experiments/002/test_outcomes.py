"""Smoke the registered grid with independent exports and planted receipt faults."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from development import ROOT, join
from harness.matched import FinalStop, ReasoningStop, Receipt, Row
from outcomes import ARMS, report


class Outcomes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "deduction"
            subprocess.run(["rustc", "--edition", "2024", ROOT / "deduction/study.rs",
                            "-o", binary], check=True)
            names = {"deduction-prompts.tsv": "prompts", "deduction-keys.tsv": "keys",
                     "proof-depths.tsv": "proof-depths"}
            exports = {name: subprocess.check_output([binary, mode, "development"])
                       for name, mode in names.items()}
            prompts, keys = (Path(directory) / f"recall-{kind}.tsv" for kind in ("prompts", "keys"))
            subprocess.run([sys.executable, "-B", ROOT / "recall/fixtures.py", "dev",
                            prompts, keys], check=True)
            exports.update({path.name: path.read_bytes() for path in (prompts, keys)})
            for name in ("recall/choices.tsv", "deduction/baselines.tsv"):
                exports[name] = (ROOT / name).read_bytes()
        cls.exports = exports
        cls.cases = join(
            [(exports["deduction-prompts.tsv"].decode(), exports["deduction-keys.tsv"].decode()),
             (exports["recall-prompts.tsv"].decode(), exports["recall-keys.tsv"].decode())],
            exports["recall/choices.tsv"].decode(),
        )
        rows = []
        for arm, cap in zip(ARMS, (0, 128, 512)):
            for offset, case in enumerate(cls.cases):
                receipt = Receipt(10, int(bool(cap)), int(bool(cap)), 2, 12,
                                  ReasoningStop.NATURAL if cap else ReasoningStop.DISABLED,
                                  FinalStop.COMPLETE, case.expected)
                if arm == "thinking-512" and case.id == "single-step-decisive":
                    receipt = replace(receipt, final_stop=FinalStop.FINAL_LIMIT, final_tokens=16)
                rows.append(Row(case.id, case.family, arm, cap, 16, 20270101 + offset, receipt,
                                receipt.final_stop is FinalStop.COMPLETE))
        cls.rows = tuple(rows)

    def test_truncated_apparent_answer_is_not_a_change_or_success(self):
        result = report(self.cases, self.rows[::-1], self.exports)
        json.dumps(result)
        thinking = result["arms"]["thinking-512"]
        self.assertEqual(thinking["total"]["episodes"], 108)
        self.assertEqual(thinking["case_scores"]["logic"], dict(correct=23, total=24))
        self.assertEqual(thinking["scores"]["decisive"]["changed"], 5)
        self.assertEqual(thinking["scores"]["decisive"]["both_complete"], 5)
        contrast = result["comparisons"]["thinking-512-vs-instruct"]["groups/decisive"]
        self.assertEqual(contrast, dict(both_correct=5, first_only=0, second_only=1,
                                        neither=0, total=6, delta_correct=-1))
        self.assertEqual(thinking["scores"]["query"]["strongest_shortcut_correct"], 0)
        self.assertEqual(thinking["scores"]["evidence-recovery/missing"]["shortcuts"]
                         ["always_missing"], 12)
        self.assertEqual(result["cases"]["single-step-original"]["query_depth"], 1)
        self.assertEqual(result["archive_only"], dict(correct_max=12, total=24,
                                                       query_pairs_correct_max=0,
                                                       query_pairs_total=12))

    def test_refuses_incomplete_reference_depths_and_shortcuts(self):
        for name in ("proof-depths.tsv", "deduction/baselines.tsv"):
            exports = dict(self.exports)
            exports[name] = b"\n".join(exports[name].splitlines()[:-1]) + b"\n"
            with self.assertRaises(ValueError):
                report(self.cases, self.rows, exports)

    def test_refuses_incomplete_duplicate_and_inconsistent_rows(self):
        for rows in (self.rows[:-1], self.rows[:-1] + self.rows[:1],
                     (replace(self.rows[0], correct=False),) + self.rows[1:]):
            with self.assertRaises(ValueError):
                report(self.cases, rows, self.exports)


if __name__ == "__main__":
    unittest.main()
