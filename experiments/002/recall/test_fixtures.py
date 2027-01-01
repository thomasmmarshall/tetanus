#!/usr/bin/env python3
"""Audit fixture layout and the control contrasts independently of the renderer."""

import contextlib
import io
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from fixtures import evidence_baselines, fixtures, show_baselines, write


def subject_groups(split):
    groups = {}
    for row in fixtures(split):
        groups.setdefault(row.id.rsplit("-", 1)[0], {})[row.variant] = row
    return list(groups.values())


def records(prompt):
    return [tuple(line.split(" = ")) for line in prompt.splitlines() if " = " in line]


class FixturesTest(unittest.TestCase):
    def test_family_and_label_balance(self):
        calibration = list(fixtures("calibration"))
        development = list(fixtures("dev"))
        self.assertEqual(len(calibration), 28)
        self.assertEqual(len(development), 84)
        self.assertEqual(len({row.id for row in development}), len(development))
        self.assertTrue({row.family for row in calibration}.isdisjoint(
            {row.family for row in development}
        ))
        for family in {row.family for row in development}:
            labels = [row.label for row in development
                      if row.family == family and row.variant == "direct"]
            self.assertEqual(len(labels), 4)
            self.assertEqual(len(set(labels)), 4)
        archive_targets = [row.label for row in calibration + development
                           if row.variant in ("distracted", "replaced")]
        self.assertEqual(len(set(archive_targets)), len(archive_targets))
        with self.assertRaises(KeyError):
            list(fixtures("sealed"))

    def test_matched_controls(self):
        positions = Counter()
        for variants in subject_groups("dev"):
            direct = variants["direct"]
            paraphrase = variants["paraphrase"]
            self.assertNotEqual(direct.prompt, paraphrase.prompt)
            self.assertEqual(direct.label, paraphrase.label)
            self.assertFalse(re.search(rf"\b{direct.label}\b", direct.prompt.lower()))
            self.assertFalse(re.search(rf"\b{direct.label}\b", paraphrase.prompt.lower()))

            oracle = records(variants["oracle"].prompt)
            self.assertEqual(len(oracle), 1)
            subject, target = oracle[0]
            self.assertEqual(target, variants["oracle"].label)
            self.assertNotEqual(target, direct.label)
            rows = records(variants["distracted"].prompt)
            index = rows.index(oracle[0])
            positions[index] += 1
            self.assertEqual(len(rows), 3)
            self.assertEqual(records(variants["reordered"].prompt), rows[1:] + rows[:1])
            self.assertEqual(variants["reordered"].label, target)
            self.assertEqual(variants["distracted"].label, target)
            self.assertEqual(len([key for key, _ in rows if key == subject]), 1)

            changed = records(variants["replaced"].prompt)
            self.assertEqual(len(changed), len(rows))
            self.assertEqual(changed[:index] + changed[index + 1:], rows[:index] + rows[index + 1:])
            self.assertEqual(changed[index], (subject, variants["replaced"].label))
            self.assertNotEqual(changed[index][1], target)

            absent = records(variants["missing"].prompt)
            self.assertNotIn(subject, dict(absent))
            self.assertEqual(variants["missing"].label, "missing")
        self.assertEqual(positions, {0: 4, 1: 4, 2: 4})

    def test_same_archive_requires_query_specific_answers(self):
        for split in ("calibration", "dev"):
            cases = subject_groups(split)
            by_archive = {}
            subjects_by_family = {}
            for variants in cases:
                oracle = variants["oracle"]
                subject, _ = records(oracle.prompt)[0]
                subjects_by_family.setdefault(oracle.family, set()).add(subject)
                for arm in ("distracted", "missing"):
                    row = variants[arm]
                    archive = tuple(records(row.prompt))
                    by_archive.setdefault((row.family, archive), []).append(row)
                    self.assertIn(f"exact subject {subject}?", row.prompt)
                    self.assertEqual(dict(archive).get(subject, "missing"), row.label)
            self.assertEqual(len(by_archive), len(cases))
            for (family, archive), pair in by_archive.items():
                self.assertEqual({key for key, _ in archive} & subjects_by_family[family],
                                 {key for key, _ in archive})
                self.assertEqual(len({key for key, _ in archive}), 3)
                self.assertEqual(len({label for _, label in archive}), 3)
                self.assertEqual(len(pair), 2)
                self.assertEqual({row.variant for row in pair}, {"distracted", "missing"})
                self.assertEqual(len({row.label for row in pair}), 2)
                self.assertNotEqual(pair[0].prompt, pair[1].prompt)
                self.assertEqual(evidence_baselines(pair[0].prompt),
                                 evidence_baselines(pair[1].prompt))

    def test_exports_are_deterministic_and_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            task_path = Path(tmp) / "tasks.tsv"
            key_path = Path(tmp) / "key.tsv"
            write("dev", task_path, key_path)
            before = (task_path.read_bytes(), key_path.read_bytes())
            write("dev", task_path, key_path)
            self.assertEqual(before, (task_path.read_bytes(), key_path.read_bytes()))
            tasks = task_path.read_text().splitlines()
            keys = key_path.read_text().splitlines()
            self.assertEqual(tasks[0], "id\tfamily\tcapability\tvariant\tdepth\tprompt")
            self.assertEqual(keys[0], "id\tlabel")
            expected_rows = list(fixtures("dev"))
            self.assertEqual(len(tasks) - 1, len(expected_rows))
            self.assertEqual(len(keys) - 1, len(expected_rows))
            for task, key, expected in zip(tasks[1:], keys[1:], expected_rows):
                case_id, family, capability, variant, depth, prompt = task.split("\t")
                self.assertEqual((case_id, family, capability, variant, depth),
                                 (expected.id, expected.family, expected.capability,
                                  expected.variant, "0"))
                self.assertEqual(prompt.replace(r"\n", "\n"), expected.prompt)
                self.assertEqual(key.split("\t"), [case_id, expected.label])
                self.assertRegex(expected.label, r"^[a-z]+$")
            with self.assertRaises(ValueError):
                write("dev", task_path, task_path)

    def test_public_choice_sets_cover_choices_without_case_ids(self):
        choices_file = Path(__file__).with_name("choices.tsv")
        header, *lines = choices_file.read_text().splitlines()
        self.assertEqual(header, "capability\tlabel")
        self.assertEqual(lines, sorted(set(lines)))
        choices = {}
        for line in lines:
            capability, label = line.split("\t")
            self.assertRegex(label, r"^[a-z]+$")
            choices.setdefault(capability, set()).add(label)
        self.assertEqual(set(choices), {"factual-recall", "evidence-recovery"})
        self.assertIn("unknown", choices["factual-recall"])
        for row in (*fixtures("calibration"), *fixtures("dev")):
            self.assertIn(row.label, choices[row.capability])
            if row.capability == "evidence-recovery":
                self.assertLessEqual({value for _, value in records(row.prompt)},
                                     choices[row.capability])

    def test_baseline_control_signature(self):
        cases = subject_groups("dev")[0]
        predictions = evidence_baselines(cases["distracted"].prompt, " paris\n")
        self.assertEqual(predictions, {
            "first": "zavik", "last": "tesim", "frequency": "zavik",
            "query_blind_key_order": "zavik",
            "always_missing": "missing", "recall_reuse": "paris",
        })
        with contextlib.redirect_stdout(io.StringIO()) as output:
            show_baselines("dev")
        lines = output.getvalue().splitlines()
        self.assertEqual(len(lines), 44)
        self.assertIn("missing\talways_missing\t12\t12", lines)
        self.assertIn("distracted\tfirst\t4\t12", lines)
        self.assertIn("oracle\tfrequency\t12\t12", lines)
        self.assertIn("position_pair\tfirst\t0\t12", lines)
        self.assertIn("value_flip_pair\tfirst\t4\t12", lines)
        self.assertIn("same_archive\tquery_blind_ceiling\t12\t24", lines)
        self.assertIn("position_pair\tquery_blind_key_order\t3\t12", lines)
        self.assertIn("value_flip_pair\trecall_reuse\t0\t12", lines)


if __name__ == "__main__":
    unittest.main()
