import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import all_layers
import first_token
import layer_compare


class AllLayerTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.output = root / "runs" / "case"
        self.args = ["all_layers", "--output-dir", str(self.output), "--cpu", "cpu",
                     "--reference", "f64", "--reference-verification", "verification", "--released"]
        self.archives = layer_compare.Archives({"sha256": "model"}, {"cpu_trace_sha256": "cpu"}, {}, {}, {})
        self.report = {"parity": "Unchecked", "hashes": {"metal_trace_sha256": "trace"}}

        def mock(module, name, **kwargs):
            return stack.enter_context(patch.object(module, name, **kwargs))

        stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(patch.object(first_token, "ROOT", root))
        stack.enter_context(patch.object(sys, "platform", "darwin"))
        mock(all_layers.platform, "machine", return_value="arm64")
        mock(all_layers.platform, "platform", return_value="fixture")
        mock(all_layers.subprocess, "check_output", return_value="fixture")
        self.load = mock(layer_compare, "load_archives", return_value=self.archives)
        self.build = mock(first_token, "executable", return_value=(["build"], Path("worker"), "digest"))
        self.worker = mock(first_token, "observed_run")
        self.compare = mock(layer_compare, "compare", return_value=self.report)

    def invoke(self):
        with patch.object(sys, "argv", self.args):
            all_layers.main()

    def test_requires_release_and_validated_controls_before_build(self):
        self.args.pop()
        with self.assertRaises(SystemExit):
            self.invoke()
        self.load.assert_not_called()
        self.args.append("--released")
        self.load.side_effect = ValueError("bad receipt")
        with self.assertRaises(SystemExit):
            self.invoke()
        self.build.assert_not_called()
        self.worker.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_refuses_to_reuse_existing_capture(self):
        self.output.mkdir(parents=True)
        with self.assertRaises(SystemExit):
            self.invoke()
        self.worker.assert_not_called()

    def test_telemetry_failure_stops_before_comparison(self):
        self.worker.side_effect = ValueError("swap-outs increased")
        with self.assertRaises(SystemExit):
            self.invoke()
        self.worker.assert_called_once()
        self.compare.assert_not_called()
        self.assertFalse((self.output / "comparison.json").exists())

    def test_no_report_for_nonfinite_diagnostics(self):
        self.report["error"] = float("nan")
        with self.assertRaises(SystemExit):
            self.invoke()
        self.assertFalse((self.output / "comparison.json").exists())

    def test_no_report_for_missing_trace(self):
        self.compare.side_effect = FileNotFoundError("metal.json")
        with self.assertRaises(SystemExit):
            self.invoke()
        self.assertFalse((self.output / "comparison.json").exists())

    def test_one_exact_observed_worker_reuses_verified_rows(self):
        self.invoke()
        self.load.assert_called_once_with(Path("cpu"), Path("f64"), Path("verification"))
        self.worker.assert_called_once()
        command, output, env = self.worker.call_args.args
        self.assertEqual(output, self.output)
        self.assertEqual(command, ["worker", "--exact", "inspect::joined_zero::pinned_all_layers", "--ignored"])
        self.assertEqual(env["TETANUS_ALL_LAYERS_RELEASE"], "1")
        metal = self.output / "metal.json"
        self.assertEqual(env["TETANUS_ALL_LAYERS_TRACE"], str(metal))
        self.compare.assert_called_once_with(self.archives, metal)
        self.assertIs(self.compare.call_args.args[0], self.archives)
        provenance = json.loads((self.output / "provenance.json").read_text())
        self.assertEqual(provenance["hashes"], self.archives.hashes)
        self.assertEqual(provenance["binary_sha256"], "digest")
        self.assertEqual(json.loads((self.output / "comparison.json").read_text()), self.report)


if __name__ == "__main__":
    unittest.main()
