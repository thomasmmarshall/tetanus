import copy
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from check_replay import MANIFEST, canonical, control_settings, expected, read_json, summary


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.spec = read_json(MANIFEST)
        self.record = {**expected(self.spec), "control": control_settings(self.spec)}

    def test_frozen_work(self):
        self.assertEqual(summary(self.record), {
            "pp512": {
                "batches": 1, "tokens": 512, "logits": 1,
                "depth_before": 0, "depth_after": 512,
                "sha256": "1ded73b8880c14f03fa2f565f62444aa2177e7ec3ffcf953fadcc070bf2641c4",
            },
            "tg128": {
                "batches": 128, "tokens": 128, "logits": 128,
                "depth_before": 0, "depth_after": 128,
                "sha256": "9175551d0e01c5dd85d2252c734db771dd1518240f1d6f2cce9c6fb0f3046021",
            },
        })
        model = self.spec["model"]
        lock = (MANIFEST.parents[2] / "baseline-models.lock").read_text()
        row, = [line.split() for line in lock.splitlines() if line.startswith(model["id"] + " ")]
        self.assertEqual((model["revision"], model["bytes"], model["sha256"]),
                         (row[2], int(row[4]), row[5]))

    def compare(self, left, right):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("left.json", "right.json")]
            paths[0].write_text(canonical(left))
            paths[1].write_text(canonical(right))
            return subprocess.run(
                [sys.executable, "-B", str(MANIFEST.with_name("check_replay.py")), "check", *paths],
                capture_output=True, text=True, check=False,
            )

    def test_matching_controls_and_one_token_negative_control(self):
        other = copy.deepcopy(self.record)
        result = self.compare(self.record, other)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), canonical(summary(self.record)))
        other["workloads"]["tg128"]["batches"][17]["tokens"][0]["id"] ^= 1
        for left, right in ((self.record, other), (other, other)):
            result = self.compare(left, right)
            self.assertEqual(result.returncode, 1)
            self.assertIn("workloads.tg128.batches[17].tokens[0].id", result.stderr)
            self.assertEqual(result.stdout, "")

    def test_other_mismatches(self):
        cases = [
            (("control", "engine"), "different engine"),
            (("control", "build"), 13369),
            (("control", "revision"), "different revision"),
            (("control", "workloads", "pp512", "n_threads_batch"), 1),
            (("control", "workloads", "tg128", "n_threads"), 1),
            (("control", "workloads", "tg128", "n_batch"), 128),
            (("effective", "transformer_devices", 12), "cpu"),
            (("workloads", "tg128", "termination"), "eos"),
            (("workloads", "tg128", "batches", 0, "depth_before"), 1),
            (("workloads", "pp512", "batches", 0, "depth_after"), 511),
            (("workloads", "tg128", "batches", 0, "tokens", 0, "logits"), 1),
            (("workloads", "tg128", "batches", 0, "tokens", 0, "position"), 1),
        ]
        for keys, replacement in cases:
            with self.subTest(keys=keys):
                other = copy.deepcopy(self.record)
                parent = other
                for key in keys[:-1]:
                    parent = parent[key]
                parent[keys[-1]] = replacement
                result = self.compare(self.record, other)
                self.assertEqual(result.returncode, 1)
                self.assertIn(str(keys[-1]), result.stderr)

    def test_control_limits_follow_pinned_causal_context(self):
        requested = self.spec["llama_cpp"]
        controls = self.record["control"]["workloads"]
        for name, workload in self.spec["workloads"].items():
            with self.subTest(workload=name):
                # The E01 requested contexts are already 256-aligned.
                batch = min(workload["context"], requested["batch"])
                microbatch = min(batch, requested["microbatch"] or requested["batch"])
                self.assertEqual((controls[name]["n_batch"], controls[name]["n_ubatch"]),
                                 (batch, microbatch))

    def test_control_microbatch_split_fails_at_same_work_counts(self):
        other = copy.deepcopy(self.record)
        other["control"]["workloads"]["pp512"]["n_ubatch"] = 256
        result = self.compare(self.record, other)
        self.assertEqual(result.returncode, 1)
        self.assertIn("control.workloads.pp512.n_ubatch", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_missing_control_settings(self):
        other = copy.deepcopy(self.record)
        del other["control"]
        result = self.compare(self.record, other)
        self.assertEqual(result.returncode, 1)
        self.assertIn("missing control settings", result.stderr)


if __name__ == "__main__":
    unittest.main()
