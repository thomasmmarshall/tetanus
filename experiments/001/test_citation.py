"""Integration checks against the built Rust fixture generator and raw scorer."""
from collections import Counter
import unittest

import citation as c


class Citation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs, cls.scores = c.rehearse()

    def test_matrix(self):
        self.assertEqual(self.jobs, c.schedule())
        cells = Counter((j.present, j.guide, j.worksheet) for j in self.jobs)
        self.assertEqual(cells, {
            (True, False, False): 12, (True, False, True): 12,
            (True, True, False): 12, (True, True, True): 12,
            (False, False, False): 4, (False, True, False): 4,
        })
        for j in self.jobs:
            score = self.scores[j]
            self.assertEqual(score["evidence"], str(j.guide).lower())
            self.assertEqual(score["omitted"], "0" if j.guide else "1")
            self.assertEqual(score["extra"], "0")
            for field in ("amounts", "decision", "missing"):
                self.assertEqual(score[field], str(j.worksheet or not j.present).lower())
            self.assertEqual(score["correct"], str(j.guide and (j.worksheet or not j.present)).lower())

    def test_prompt(self):
        case = ("[I1] Invoice I1 references order O1, receipt R1 and the sole applicable "
                "policy P1. It bills 10 units at 3000 pence per unit, totaling 30000 pence.")
        for guide in (False, True):
            self.assertEqual(c.compose(case, guide, False), c.compose(case, guide, True))
        case += "\n[R1] Goods receipt R1 confirms 8 units received against order O1."
        self.assertEqual(c.compose(case, False, False), case + c.FORMAT)
        self.assertEqual(c.compose(case, True, True), case + c.FORMAT +
                         "\nCite the invoice, its purchase order, the applicable policy and the "
                         "referenced goods receipt if available. Include no other records. If the "
                         "receipt is unavailable, put its ID only in the missing field."
                         "\nArithmetic worksheet before policy is applied: confirmed units multiplied "
                         "by the price per unit = 24000 pence. Billed total minus that product = 6000 pence.")

    def test_raw_scorer(self):
        job = next(j for j in self.jobs if j.worksheet and j.guide)
        answer = c.scripted_reply(job.prompt)
        self.assertEqual(c.grade(job, answer + " "), {"correct": "false", "schema_error": "true"})
        extra = c.grade(job, answer.replace("evidence=", "evidence=X0,"))
        self.assertEqual((extra["extra"], extra["omitted"], extra["correct"]), ("1", "0", "false"))

    def test_pairs(self):
        for present, wins in ((True, 6), (False, 2)):
            self.assertEqual(c.paired_counts(self.jobs, self.scores, present),
                             dict(wins=wins, losses=0, both=0, neither=0))
        families = sorted({j.family for j in self.jobs if j.present})
        def passes(j):
            index = families.index(j.family)
            return index in ((1, 2) if j.guide else (0, 1)) or j.world == "a"
        scores = {j: {"correct": str(j.present and passes(j)).lower()} for j in self.jobs}
        self.assertEqual(c.paired_counts(self.jobs, scores, True),
                         dict(wins=1, losses=1, both=1, neither=3))
        with self.assertRaises(ValueError):
            c.paired_counts(self.jobs + self.jobs[:1], scores, True)
        with self.assertRaises(ValueError):
            c.paired_counts(self.jobs[1:], {j: scores[j] for j in self.jobs[1:]}, True)
        scores.popitem()
        with self.assertRaises(ValueError):
            c.paired_counts(self.jobs, scores, True)


if __name__ == "__main__":
    unittest.main()
