import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import block_zero


def trace_fixture():
    return {
        arm: {name: [0.0] * (rows * cols)
              for name, (rows, cols) in block_zero.SHAPES.items()}
        for arm in ("cpu", "metal")
    }


class BlockZeroTests(unittest.TestCase):
    def test_requires_complete_finite_arms(self):
        for mutate in (
            lambda trace: trace.pop("cpu"),
            lambda trace: trace["metal"].pop("v"),
            lambda trace: trace["cpu"]["residual"].pop(),
            lambda trace: trace["cpu"]["residual"].__setitem__(0, [1]),
            lambda trace: trace["cpu"]["residual"].__setitem__(0, True),
            lambda trace: trace["cpu"]["residual"].__setitem__(0, float("inf")),
            lambda trace: trace["cpu"]["residual"].__setitem__(0, float("nan")),
            lambda trace: trace["cpu"]["residual"].__setitem__(0, 1e50),
        ):
            trace = trace_fixture()
            mutate(trace)
            with self.assertRaises(ValueError):
                block_zero.validated_taps(trace)

    def test_same_source_value_cache_requires_exact_rounding_and_widening(self):
        trace = trace_fixture()
        cpu = trace["cpu"]
        # A shortest round-trip F32 decimal just above an F16 midpoint
        # becomes an exact tie upon restoring its stored F32 precision.
        cpu["v"][:2] = [1.0004883, -0.0]
        cpu["v_cache"][:2] = [1.0, -0.0]
        block_zero.validated_taps(trace)
        for index, value in [(0, 1.0000001), (0, 1.0009765625), (1, 0.0)]:
            original = cpu["v_cache"][index]
            cpu["v_cache"][index] = value
            with self.assertRaisesRegex(ValueError, "exact same-arm F16 rounding"):
                block_zero.validated_taps(trace)
            cpu["v_cache"][index] = original

    def test_key_cache_ignores_only_zero_sign(self):
        trace = trace_fixture()
        metal = trace["metal"]
        metal["k_rope"][:2] = [1.0004883, -0.0]
        metal["k_cache"][:2] = [1.0, 0.0]
        block_zero.validated_taps(trace)
        metal["k_cache"][0] = 1.0009765625
        with self.assertRaisesRegex(ValueError, r"metal\.k_cache\[0\]"):
            block_zero.validated_taps(trace)

    def test_diagnostics_report_coordinates_and_ignore_zero_sign(self):
        trace = trace_fixture()
        trace["metal"]["q_norm"][0] = -0.0
        trace["metal"]["q_norm"][129] = -1.0
        trace["metal"]["q_norm"][257] = 2.0
        result = block_zero.diagnostics(block_zero.validated_taps(trace))
        self.assertEqual(result["q_norm"]["first_difference"], (1, 1))
        self.assertEqual(result["q_norm"]["worst"], (2, 1))
        self.assertEqual(result["q_norm"]["max_abs"], 2)
        self.assertEqual(result["q_norm"]["rms_abs"], (5 / 2048) ** 0.5)
        self.assertIsNone(result["q_rope"]["first_difference"])

    def test_duplicate_trace_keys_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "duplicate trace key"):
            json.loads('{"cpu":{"v":[],"v":[]},"metal":{}}',
                       object_pairs_hook=block_zero.unique_object)

    def test_main_requires_release_and_records_only_successful_capture(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.ExitStack() as stack:
            root = Path(temporary).resolve()
            output = root / "runs" / "synthetic"
            binary = root / "worker"

            def worker(command, destination, env):
                self.assertEqual(command, [str(binary), "--exact", block_zero.TEST, "--ignored"])
                self.assertEqual(destination, output)
                self.assertEqual(env["TETANUS_BLOCK_ZERO_RELEASE"], "1")
                Path(env["TETANUS_BLOCK_ZERO_TRACE"]).write_text(json.dumps(trace_fixture()))

            stack.enter_context(patch.object(block_zero, "ROOT", root))
            stack.enter_context(patch.object(sys, "platform", "darwin"))
            stack.enter_context(patch.object(block_zero.platform, "machine", return_value="arm64"))
            stack.enter_context(patch.object(block_zero.platform, "platform", return_value="fixture"))
            stack.enter_context(patch.object(block_zero, "pin", return_value={"sha256": "pin"}))
            stack.enter_context(patch.object(block_zero.subprocess, "check_output", return_value="fixture"))
            build = stack.enter_context(patch.object(block_zero, "executable", return_value=([], binary, "hash")))
            run = stack.enter_context(patch.object(block_zero, "observed_run", side_effect=worker))
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            argv = ["block_zero", "--output-dir", str(output)]
            with patch.object(sys, "argv", argv), self.assertRaises(SystemExit):
                block_zero.main()
            build.assert_not_called()
            run.assert_not_called()
            with patch.object(sys, "argv", [*argv, "--released"]):
                block_zero.main()
            run.assert_called_once()
            report = json.loads((output / "comparison.json").read_text())
            self.assertEqual(report["parity"], "Unchecked")
            self.assertEqual(report["diagnostics"]["residual"]["count"], 2048)


if __name__ == "__main__":
    unittest.main()
