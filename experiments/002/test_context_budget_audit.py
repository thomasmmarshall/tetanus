import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from context_budget_audit import audit, cross_check, main


def inventory(required=2048):
    return {
        "event": "inventory",
        "cells": 324,
        "arms": {
            arm: {
                "cells": 108,
                "max_prompt": required - reserve,
                "max_required": required,
                "over": {"1024": int(required > 1024), "1536": int(required > 1536)},
            }
            for arm, reserve in [("instruct", 16), ("thinking-128", 145), ("thinking-512", 529)]
        },
    }


class ContextBudgetAudit(unittest.TestCase):
    def test_registered_boundary(self):
        self.assertEqual(set(audit(inventory()).values()), {0})
        self.assertEqual(set(audit(inventory(2049)).values()), {-1})

    def test_reduced_context_counts_are_strict(self):
        self.assertEqual(set(audit(inventory(1536)).values()), {512})
        self.assertEqual(set(audit(inventory(1024)).values()), {1024})
        data = inventory(1536)
        data["arms"]["instruct"]["over"]["1536"] = 1
        with self.assertRaisesRegex(ValueError, "above 1536"):
            audit(data)
        data = inventory()
        data["arms"]["instruct"]["over"]["1536"] = 2
        with self.assertRaisesRegex(ValueError, "above 1536"):
            audit(data)

    def test_cross_checks_histogram_digest_and_all_counts(self):
        data = inventory()
        histograms = {
            arm: {"1": 107, str(row["max_prompt"]): 1}
            for arm, row in data["arms"].items()
        }

        def digest():
            payload = json.dumps(histograms, sort_keys=True, separators=(",", ":"))
            return hashlib.sha256(payload.encode()).hexdigest()

        self.assertEqual(set(cross_check(data, histograms, digest()).values()), {0})
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            cross_check(data, histograms, "wrong")
        histograms["instruct"]["1"] = 108
        with self.assertRaisesRegex(ValueError, "exactly 108"):
            cross_check(data, histograms, digest())
        histograms["instruct"] = {"1025": 107, "2032": 1}
        with self.assertRaisesRegex(ValueError, "count above 1024"):
            cross_check(data, histograms, digest())

    def test_cli_rejects_duplicate_keys_before_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            summary = Path(folder) / "summary.json"
            histograms = Path(folder) / "histograms.json"
            argv = ["context-budget-audit", str(summary), str(histograms), ""]
            for duplicate, clean in [(summary, histograms), (histograms, summary)]:
                duplicate.write_text('{"instruct":{"1":2,"1":3}}')
                clean.write_text("{}")
                with patch("sys.argv", argv), patch("sys.stderr") as stderr:
                    with self.assertRaises(SystemExit) as exit_status:
                        main()
                    self.assertEqual(exit_status.exception.code, 1)
                    stderr.write.assert_called_once_with("duplicate JSON key '1'\n")

    def test_rejects_missing_cells_or_wrong_closure(self):
        data = inventory()
        data["arms"]["thinking-128"]["cells"] = 107
        with self.assertRaisesRegex(ValueError, "expected 108"):
            audit(data)
        data = inventory()
        data["arms"]["thinking-128"]["max_prompt"] += 1
        with self.assertRaisesRegex(ValueError, "registered reserve"):
            audit(data)


if __name__ == "__main__":
    unittest.main()
