"""Synthetic full-prefix oracle vectors. No subprocess, torch or model access."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import greedy_oracle as go


class Calibration(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.receipt = self.root / "receipt.json"
        self.model = go.ft.pin()
        self.ggml = self.root / "ggml"
        self.ggml.write_bytes(b"synthetic")
        stack.enter_context(patch.object(go, "GGML", go.ft.file_sha256(self.ggml)))
        stack.enter_context(patch.object(go, "VOCAB", 4))
        stack.enter_context(patch.dict(go.ACTIVATION_WIDTHS, {k: 2 for k in go.ACTIVATION_WIDTHS}))
        stack.enter_context(patch.object(go, "clean_commit", return_value="a" * 40))
        self.probe = stack.enter_context(patch.object(go, "HostProbe")).return_value
        self.probe.error = None
        self.probe.page_bytes = 16384
        self.probe.flagged = False
        self.probe.swap_bytes = 0
        self.launch = stack.enter_context(patch.object(go.ft, "launch", side_effect=self.draw))
        self.prefixes = []
        self.corrupt = lambda trace: None

    def draw(self, command, seconds, check_stop, *, poll_worker, stdout, stderr):
        self.assertEqual(seconds, 120)
        poll_worker(123)
        tokens = list(map(int, command[command.index("--tokens") + 1].split(",")))
        self.prefixes.append(tokens)
        proof = {k: self.model[k] for k in ("repo", "revision", "filename", "sha256")}
        stdout.write(json.dumps(dict(verified_model=proof, torch="2.0.1")).encode())
        scores = [[1, 2, 3, 3], [0, -1, -1, -1], [0, 1, 0, 0]]
        trace = dict(tokens=tokens, logits=scores[:len(tokens)],
                     activations={name: [[i, 0] for i in range(len(tokens))]
                                  for name in go.ACTIVATION_WIDTHS})
        self.corrupt(trace)
        Path(command[-1]).write_text(json.dumps(trace))
        return 0

    def run_capture(self):
        return go.capture(self.root, self.root / "unused", self.ggml, "a"*40, lambda: None)

    def test_cold_prefix_chain_and_frozen_loader(self):
        sha = self.run_capture()
        self.assertEqual(self.prefixes, [[0], [0, 2], [0, 2, 0]])
        self.assertEqual(self.probe.sample.call_count, 6)
        self.probe.finish.assert_called_once()
        rows = go.load_frozen(self.receipt, sha)
        self.assertEqual(len(rows), 3)
        self.assertEqual(set(rows[0]), set(go.ft.WIDTHS))
        self.assertEqual(rows[2]["final_norm"], [2, 0])
        self.assertEqual(rows[2]["logits"], [0, 1, 0, 0])
        with self.assertRaisesRegex(ValueError, "digest"):
            go.load_frozen(self.receipt, "wrong")
        for file in ["0.trace.json", "1.verification.json", "resources.json"]:
            path = self.root / file
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                go.load_frozen(self.receipt, sha)
            path.write_bytes(original)

    def test_wrong_prefix_stops_before_next_worker(self):
        self.corrupt = lambda trace: trace.update(tokens=[False])
        with self.assertRaisesRegex(ValueError, "prefix"):
            self.run_capture()
        self.assertEqual(self.launch.call_count, 1)
        self.assertFalse(self.receipt.exists())

    def test_earlier_unused_tap_must_still_be_finite(self):
        def mutate(trace):
            if len(trace["tokens"]) == 2:
                trace["activations"]["013.q_rope"][0][0] = float("inf")
        self.corrupt = mutate
        with self.assertRaisesRegex(ValueError, "finite"):
            self.run_capture()
        self.assertEqual(self.launch.call_count, 2)
        self.probe.finish.assert_called_once()
        self.assertFalse(self.receipt.exists())

    def test_short_logits_rejected(self):
        self.corrupt = lambda trace: trace["logits"][0].pop()
        with self.assertRaisesRegex(ValueError, "width"):
            self.run_capture()

    def test_spawn_failure_survives_post_sample_and_terminal_failure(self):
        self.launch.side_effect = OSError("spawn failed")
        self.probe.sample.side_effect = [None, ValueError("after failed")]
        self.probe.finish.side_effect = ValueError("finish failed")
        with self.assertRaisesRegex(ValueError, "finish failed"):
            self.run_capture()
        records = json.loads((self.root / "resources.json").read_bytes())
        self.assertEqual(records["primary_error"], "spawn failed")
        self.assertEqual(records["workers"][0]["after_error"], "after failed")
        self.assertEqual(records["error"], "finish failed")
        self.assertFalse(self.receipt.exists())

    def test_failed_worker_and_terminal_stop_never_freeze(self):
        self.launch.side_effect = go.ft.ProcessStopped("cancelled", -9)
        self.probe.finish.side_effect = ValueError("critical")
        with self.assertRaisesRegex(ValueError, "critical"):
            self.run_capture()
        records = json.loads((self.root / "resources.json").read_bytes())
        self.assertEqual(records["workers"][0]["worker_exit_status"], -9)
        self.assertFalse(self.receipt.exists())


if __name__ == "__main__":
    unittest.main()
