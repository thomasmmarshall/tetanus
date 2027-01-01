import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import first_token
import greedy_rollout as job
import layer_sequence_compare


class RolloutTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.path = self.root / "metal.json"
        widths = dict.fromkeys(first_token.WIDTHS, 2)
        stack.enter_context(patch.object(layer_sequence_compare, "WIDTHS", widths))
        self.rows = [dict.fromkeys(widths, [0., 0.]) for _ in range(3)]
        self.rows[1]["logits"] = [-1., 0.]
        self.archives = job.Archives({"sha256": "pin"}, {}, self.rows, (0, 1, 0))
        self.trace = dict(model_sha256="pin", precision=job.PRECISION, tokens=[0, 0, 1],
                          logits=[[1., 1.00000001], [-1., 0.], [0., 0.]],
                          activations={name: [[0., 0.] for _ in range(3)]
                                       for name in widths if name != "logits"})
        self.data = dict(trace=self.trace, selected=[0, 1, 0])

    def compare(self):
        self.path.write_text(json.dumps(self.data))
        return job.compare(self.archives, self.path)

    def test_f32_tie_and_full_diagnostics(self):
        report = self.compare()
        self.assertEqual(report["parity"], "Unchecked")
        self.assertEqual(report["selected"], [0, 1, 0])
        for row in report["positions"]:
            self.assertEqual(row["metal_vs_f64"].keys(), first_token.WIDTHS.keys())
            self.assertEqual(row["selected"], row["metal_vs_f64"]["logits"]["candidate_argmax"])

    def test_worker_and_oracle_must_both_match_first_divergence(self):
        self.data["selected"][2] = 1
        with self.assertRaisesRegex(ValueError, "step 2"):
            self.compare()
        self.trace["logits"][0] = [0., 1.]
        with self.assertRaisesRegex(ValueError, "step 0"):
            self.compare()
        self.data["selected"][0] = self.trace["tokens"][1] = 1
        with self.assertRaisesRegex(ValueError, "step 0"):
            self.compare()

    def test_invalid_token_selection_or_matrix(self):
        self.data["selected"][0] = False
        with self.assertRaises(ValueError):
            self.compare()
        self.data["selected"][0] = 0
        self.trace["tokens"][2] = 0
        with self.assertRaises(ValueError):
            self.compare()
        self.trace["tokens"][2] = 1
        for name in self.trace["activations"]:
            self.trace["activations"][name][2][1] = float("nan")
            with self.assertRaises(ValueError):
                self.compare()
            self.trace["activations"][name][2][1] = 0.
        self.trace["logits"][2].pop()
        with self.assertRaises(ValueError):
            self.compare()

    def test_cli_verifies_before_build_and_passes_only_ids(self):
        output = self.root / "runs" / "case"
        argv = ["greedy_rollout", "--released", "--output-dir", str(output),
                "--receipt", "receipt", "--receipt-sha256", "a" * 64]

        import host_probe
        from test_phase_v1 import rollout

        header, rows = rollout()
        worker = self.root / "worker"
        worker.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, pathlib, sys\n"
            "env = os.environ\n"
            "assert sys.argv[1:] == ['--exact', 'inspect::joined_zero::observed_greedy_rollout', '--ignored']\n"
            "assert env['TETANUS_ROLLOUT_RELEASE'] == '1'\n"
            "assert env['TETANUS_ROLLOUT_EXPECTED'] == '0,1,0'\n"
            f"header, rows = {header!r}, {rows!r}\n"
            "header.update(pid=os.getpid(), commit=env['TETANUS_PHASE_COMMIT'])\n"
            "path = pathlib.Path(env['TETANUS_PHASE_LOG'])\n"
            "path.write_text(''.join(json.dumps(row) + '\\n' for row in [header, *rows]))\n"
            f"pathlib.Path(env['TETANUS_ROLLOUT_TRACE']).write_text({json.dumps(self.data)!r})\n"
        )
        worker.chmod(0o700)

        def capture(prefix, command, deadline):
            if command == host_probe.PRESSURE:
                return b"1\n"
            self.assertEqual(command, host_probe.VM)
            return b"Mach Virtual Memory Statistics: (page size of 16384 bytes)\nSwapouts: 7.\n"

        with (patch.object(sys, "argv", argv), patch.object(sys, "platform", "darwin"),
              patch.object(job.all_layers.platform, "machine", return_value="arm64"),
              patch.object(job.all_layers.platform, "platform", return_value="fixture"),
              patch.object(first_token, "ROOT", self.root),
              patch.object(first_token, "pin", return_value=self.archives.model),
              patch.object(job.all_layers.subprocess, "check_output",
                           side_effect=lambda cmd, **kw: "b" * 40 if cmd[1] == "rev-parse" else ""),
              patch.object(job.greedy_oracle, "load_frozen", side_effect=[ValueError("bad digest"), self.rows]) as load,
              patch.object(first_token, "executable", return_value=([], worker, "hash")) as build,
              patch.object(host_probe, "_capture", side_effect=capture),
              contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO())):
            with self.assertRaises(SystemExit):
                job.main()
            build.assert_not_called()
            job.main()
            load.assert_called_with(Path("receipt"), "a" * 64)
            build.assert_called_once_with(output, timeout=120)
            resources = json.loads((output / "resources.json").read_text())
            self.assertEqual(resources["phase_count"], 9)
            self.assertEqual(resources["worker_exit_status"], 0)
            self.assertTrue(json.loads((output / "host" / "status.json").read_text())["terminal"])
            self.assertTrue((output / "comparison.json").exists())


if __name__ == "__main__":
    unittest.main()
