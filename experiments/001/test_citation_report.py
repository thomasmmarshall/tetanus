"""Exercise the registered aggregate against synthetic rows and the real scorer."""
from dataclasses import asdict
import unittest

from citation import schedule, scripted_reply
from citation_report import report


class CitationReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs = schedule()

    def rows(self):
        return [dict(asdict(job), reply=scripted_reply(job.prompt), failure="", calls=1,
                     repeats=0, errors=0, tokens=17, ms=9, swap_pages=0, swap_increased=False)
                for job in self.jobs]

    def test_registered_contrasts_and_counts(self):
        result = report(self.rows())
        contrasts = result["comparisons"]
        self.assertEqual(contrasts["present_strict_combined"],
                         dict(pairs=6, wins=6, losses=0, both=0, neither=0, net=6))
        self.assertEqual(contrasts["all_strict_combined"]["wins"], 8)
        self.assertEqual(contrasts["absent_e"]["strict"]["wins"], 2)
        self.assertEqual(contrasts["present_evidence_e_without_a"]["wins"], 6)
        self.assertEqual(contrasts["present_evidence_e_with_a"]["wins"], 6)
        self.assertEqual(contrasts["present_amounts_a_without_e"]["wins"], 6)
        self.assertEqual(contrasts["present_amounts_a_with_e"]["wins"], 6)
        self.assertEqual(contrasts["present_strict_e_interaction"], 6)
        groups = [group for arm in result["arms"] for group in arm["policies"].values()]
        for group in groups:
            self.assertEqual(sum(group["masks"].values()), group["cost"]["episodes"])
        self.assertEqual(sum(group["cost"]["episodes"] for group in groups), 56)
        self.assertEqual(sum(group["evidence_omissions"] for group in groups), 28)
        self.assertEqual(result["cost"]["episodes"], 56)
        self.assertEqual(result["cost"]["calls"], 56)
        self.assertEqual(result["cost"]["known_tokens"], 56 * 17)

    def test_failures_exclude_entire_pairs_from_success_metrics(self):
        rows = self.rows()
        treated = [row for row in rows if row["present"] and row["guide"] and row["worksheet"]]
        invalid = treated[0]
        invalid["reply"] += " "
        forced = next(row for row in treated if row["family"] != invalid["family"])
        forced.update(failure="timeout", reply=None, tokens=None, swap_pages=3, swap_increased=True)
        result = report(rows)
        arm = next(arm for arm in result["arms"] if arm["present"] and arm["guide"] and arm["worksheet"])
        self.assertEqual(arm["passing_pairs"], dict(strict=4, amounts=4, evidence_only=4,
                                                     all_except_evidence=4))
        groups = list(arm["policies"].values())
        self.assertEqual(sum(group["masks"].get("invalid", 0) for group in groups), 1)
        self.assertEqual(sum(group["masks"].get("forced_stop", 0) for group in groups), 1)
        self.assertEqual(sum(group["failures"]["schema"] for group in groups), 1)
        self.assertEqual(sum(group["failures"]["timeout"] for group in groups), 1)
        self.assertEqual(result["cost"]["episodes_with_unknown_tokens"], 1)
        self.assertEqual(result["cost"]["swap_increased"], 1)
        self.assertEqual(result["cost"]["swap_pages"], 3)

    def test_request_info_with_available_receipt(self):
        rows = self.rows()
        row = next(row for row in rows if row["present"] and row["guide"] and not row["worksheet"])
        self.assertTrue(row["reply"].startswith("decision=request_info\n"))
        result = report(rows)
        arm = next(arm for arm in result["arms"] if arm["present"] and arm["guide"] and not arm["worksheet"])
        for group in arm["policies"].values():
            self.assertEqual(group["masks"], {"evidence": 6})
            for field in ("decision", "amounts", "missing"):
                self.assertEqual(group["failures"][field], 6)
            self.assertEqual(group["failures"]["schema"], 0)

    def test_rejects_incomplete_duplicate_and_reordered_rows(self):
        rows = self.rows()
        for bad in (rows[1:], rows + rows[:1], rows[:-1] + rows[:1],
                    rows[1:2] + rows[:1] + rows[2:]):
            with self.subTest(length=len(bad)), self.assertRaises(ValueError):
                report(bad)

    def test_rejects_invalid_row_values(self):
        corrections = (
            {"guide": not self.jobs[0].guide}, {"worksheet": 0}, {"prompt": "changed"},
            {"present": not self.jobs[0].present}, {"failure": "length"},
            {"reply": None}, {"failure": "schema", "reply": None}, {"calls": 25},
            {"calls": -1}, {"calls": True}, {"repeats": 1}, {"errors": 2},
            {"failure": "calls", "reply": None}, {"tokens": 257}, {"tokens": None},
            {"failure": "timeout", "reply": None}, {"ms": -1}, {"swap_pages": -1},
            {"swap_pages": 1}, {"swap_increased": True},
        )
        for change in corrections:
            with self.subTest(change=change), self.assertRaises(ValueError):
                rows = self.rows()
                rows[0].update(change)
                report(rows)


if __name__ == "__main__":
    unittest.main()
