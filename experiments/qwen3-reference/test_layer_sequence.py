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
import layer_sequence
import layer_sequence_compare as comparator


class SequenceSupervisorTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.output = root / "runs" / "synthetic"
        self.args = ["layer_sequence", "--output-dir", str(self.output),
                     "--reference", "trace", "--reference-verification", "receipt", "--released"]
        stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(patch.object(first_token, "ROOT", root))
        stack.enter_context(patch.object(sys, "platform", "darwin"))
        stack.enter_context(patch.object(sys, "argv", self.args))

        def mock(module, name, **kwargs):
            return stack.enter_context(patch.object(module, name, **kwargs))

        mock(all_layers.platform, "machine", return_value="arm64")
        mock(all_layers.platform, "platform", return_value="fixture")
        mock(all_layers.subprocess, "check_output", return_value="fixture")
        self.load = mock(comparator, "load_archives")
        self.load.return_value.model = {"sha256": "fixture"}
        self.load.return_value.hashes = {"reference_trace_sha256": "trace"}
        self.build = mock(first_token, "executable", return_value=([], Path("worker"), "digest"))
        self.worker = mock(first_token, "observed_run")
        self.compare = mock(comparator, "compare", return_value={"parity": "Unchecked"})

    def test_requires_release_and_rejects_single_token_cpu_argument(self):
        self.args.pop()
        with self.assertRaises(SystemExit):
            layer_sequence.main()
        self.args.extend(["--released", "--cpu", "candidate"])
        with self.assertRaises(SystemExit):
            layer_sequence.main()
        self.load.assert_not_called()
        self.worker.assert_not_called()

    def test_invalid_reference_stops_before_build(self):
        self.load.side_effect = ValueError("archive mismatch")
        with self.assertRaises(SystemExit):
            layer_sequence.main()
        self.build.assert_not_called()
        self.worker.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_build_timeout_prevents_worker_and_comparison(self):
        self.build.side_effect = first_token.ProcessStopped("build timed out", -9)
        with self.assertRaises(SystemExit) as stopped:
            layer_sequence.main()
        self.assertEqual(stopped.exception.code, 1)
        self.worker.assert_not_called()
        self.compare.assert_not_called()

    def test_worker_timeout_prevents_comparison(self):
        self.worker.side_effect = first_token.ProcessStopped("worker timed out", -9)
        with self.assertRaises(SystemExit) as stopped:
            layer_sequence.main()
        self.assertEqual(stopped.exception.code, 1)
        self.compare.assert_not_called()
        self.assertFalse((self.output / "comparison.json").exists())

    def test_partition_failure_prevents_report(self):
        self.compare.side_effect = ValueError("partition drift")
        with self.assertRaises(SystemExit):
            layer_sequence.main()
        self.worker.assert_called_once()
        self.assertFalse((self.output / "comparison.json").exists())

    def test_one_observed_worker_uses_sequence_contract(self):
        layer_sequence.main()
        self.load.assert_called_once_with(Path("trace"), Path("receipt"))
        self.worker.assert_called_once()
        command, output, env = self.worker.call_args.args
        self.assertEqual(command, ["worker", "--exact", "inspect::joined_zero::pinned_layer_sequence", "--ignored"])
        self.assertEqual(output, self.output)
        self.build.assert_called_once_with(self.output, timeout=120)
        self.assertEqual(self.worker.call_args.kwargs, {"timeout": 420})
        self.assertEqual(env["TETANUS_LAYER_SEQUENCE_RELEASE"], "1")
        metal = output / "metal.json"
        self.assertEqual(env["TETANUS_LAYER_SEQUENCE_TRACE"], str(metal))
        self.compare.assert_called_once_with(self.load.return_value, metal)
        provenance = json.loads((output / "provenance.json").read_text())
        self.assertEqual(provenance["hashes"], self.load.return_value.hashes)
        self.assertEqual(provenance["tokens"], [0, 42, 42])
        self.assertEqual(provenance["positions"], [0, 1, 2])
        self.assertEqual(provenance["partitions"], ["3", "1+1+1", "1+2", "2+1"])
        self.assertNotIn("cpu_precision", provenance)
        self.assertEqual(provenance["build_timeout_seconds"], 120)
        self.assertEqual(provenance["worker_timeout_seconds"], 420)
        self.assertEqual(json.loads((output / "comparison.json").read_text()), self.compare.return_value)


if __name__ == "__main__":
    unittest.main()
