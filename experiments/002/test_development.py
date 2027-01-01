"""Offline integration with the real generators and scripted phase receipts."""
from dataclasses import replace
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import development as dev
from harness.matched import Arm, Checkpoint, FinalStop, ReasoningStop, Receipt, Settings


ARMS = (Arm("direct", Checkpoint.INSTRUCT_2507, "fixture-direct", "Q4_K_M", 0),
        Arm("think", Checkpoint.THINKING_2507, "fixture-think", "Q4_K_M", 8,
            closure_policy="fixture"))
SETTINGS = Settings(frozenset((*dev.LOGIC, *dev.FACTS)), 4, 4096, 42)


class Development(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.binary = Path(cls.temp.name) / "fixture"
        subprocess.run(["rustc", "--edition", "2024", dev.ROOT / "deduction/study.rs",
                        "-o", cls.binary], check=True)
        cls.cases = dev.development(cls.binary)

    def run_fixture(self, faults=False):
        # Only this test double is scripted with answers.
        lookup = {case.prompt: case for case in self.cases}

        def backend(request):
            case = lookup[request.prompt]
            self.assertFalse(hasattr(request, "expected"))
            self.assertFalse(hasattr(request, "family"))
            self.assertEqual(request.choices, case.choices)
            if not request.arm.thinks:
                return Receipt(10, 0, 0, 1, 10, ReasoningStop.DISABLED, FinalStop.COMPLETE,
                               case.expected)
            receipt = Receipt(11, 2, 1, 1, 10, ReasoningStop.NATURAL, FinalStop.COMPLETE,
                              case.expected)
            if faults and case.id == "single-step-decisive":
                return replace(receipt, final_stop=FinalStop.FINAL_LIMIT, final_tokens=4)
            if faults and case.id == "dev-national-capital-1-distracted":
                return replace(receipt, answer="missing")
            return receipt

        return dev.evaluate(self.binary, ARMS, SETTINGS, backend)

    def test_complete_development(self):
        rows, totals = self.run_fixture()
        self.assertEqual(len(rows), 216)
        for arm in totals.values():
            for name in (*dev.EDITS, "recall", "position", "value", "missing", "query", "inline"):
                expected = 6 if name in dev.EDITS else 12
                self.assertEqual((arm[name]["correct"], arm[name]["total"]), (expected, expected))
            self.assertEqual(arm["decisive"]["changed"], 6)
            self.assertEqual(arm["irrelevant"]["changed"], 0)
            self.assertEqual(arm["value"]["changed"], 12)
            self.assertEqual(arm["query"]["changed"], 12)
            for rule in ("first", "last", "frequency", "always_missing",
                         "query_blind_key_order", "recall_reuse"):
                self.assertEqual(arm["query"]["baseline/" + rule], 0)
            self.assertEqual(arm["missing"]["baseline/always_missing"], 12)
            self.assertEqual(arm["position"]["changed"], 0)
            self.assertEqual(arm["position"]["baseline/recall_reuse"], 0)
            self.assertEqual(arm["evidence-recovery/missing"]["correct"], 12)
            self.assertEqual(arm["national-capital/factual-recall/direct"]["correct"], 4)

    def test_faults_and_incomplete_receipts(self):
        rows, totals = self.run_fixture(True)
        bad = totals["think"]
        self.assertEqual(bad["decisive"], dict(total=6, correct=5, incomplete=1, changed=5))
        for name in ("position", "value", "query"):
            self.assertEqual(bad[name]["correct"], 11)
            self.assertEqual(totals["direct"][name]["correct"], 12)
        single = rows[::2]
        for broken in (rows, single[:-1], single[:-1] + single[:1]):
            with self.assertRaises(ValueError):
                dev.paired(self.cases, broken)

    def test_bad_archive_aborts_before_backend(self):
        index = next(i for i, case in enumerate(self.cases) if case.id.endswith("-distracted"))
        case = self.cases[index]
        before, text, after = case.prompt.partition(dev.archive_text(case.prompt))
        reversed_rows = "\n".join(reversed(text.splitlines()))
        for archive, error in ((reversed_rows, "unmatched"), ("broken", "invalid archive")):
            cases = list(self.cases)
            cases[index] = replace(case, prompt=before + archive + after)
            backend = Mock()
            with patch.object(dev, "development", return_value=cases), self.assertRaisesRegex(ValueError, error):
                dev.evaluate(self.binary, ARMS, SETTINGS, backend)
            backend.assert_not_called()

    def test_reject_inverted_control(self):
        original = dev.join

        def corrupt(exports, vocabulary):
            tasks, keys = exports[0]
            lines = keys.splitlines()
            for index, line in enumerate(lines):
                if line.startswith("single-step-irrelevant\t"):
                    label = "NO" if line.endswith("YES") else "YES"
                    lines[index] = "single-step-irrelevant\t" + label
            return original([(tasks, "\n".join(lines)), exports[1]], vocabulary)

        with patch.object(dev, "join", corrupt), self.assertRaisesRegex(ValueError, "contrast key"):
            dev.development(self.binary)

    def test_reject_foreign_or_duplicate_inputs(self):
        header = "id\tfamily\tcapability\tvariant\tdepth\tprompt\n"
        item = "single-step-original\tdirect-tag\tdeduction\toriginal\t1\tTest\n"
        vocabulary = (dev.ROOT / "recall/choices.tsv").read_text()
        for rows, error in ((item, "roster"), (item * 2, "duplicate")):
            with self.assertRaisesRegex(ValueError, error):
                dev.join([(header + rows, "id\tlabel\n")], vocabulary)


if __name__ == "__main__":
    unittest.main()
