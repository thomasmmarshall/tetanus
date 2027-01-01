import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import first_token
import sequence_observation as job


class ObservationTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.output = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.stderr = stack.enter_context(contextlib.redirect_stderr(io.StringIO()))

        def mock(module, name, **options):
            return stack.enter_context(patch.object(module, name, **options))

        self.header = dict(commit="a" * 40, pid=34, page_bytes=16384, pool=False)
        self.events = []
        self.probe = mock(job, "HostProbe").return_value
        self.probe.page_bytes = 16384
        self.probe.swap_bytes = 16384
        self.probe.flagged = True
        self.probe.start.side_effect = lambda: self.events.append("baseline")
        self.probe.poll.side_effect = lambda: self.events.append("poll")
        self.probe.finish.side_effect = lambda: self.events.append("terminal")
        self.validate = mock(job.phase_v1, "validate", return_value=(self.header, [{"pressure_level": 1}]))
        self.monitor = mock(job, "Monitor")
        mock(job.time, "monotonic_ns", return_value=1_000)

        def worker(command, timeout, check_stop, *, poll_worker, env, **kwargs):
            self.events.append("worker")
            self.assertEqual(timeout, 420)
            self.assertEqual(env["TETANUS_PHASE_COMMIT"], "a" * 40)
            path = self.output / "phases.jsonl"
            self.assertEqual(env["TETANUS_PHASE_LOG"], str(path))
            path.write_bytes(b"raw")
            poll_worker(34)
            self.events.append("reaped")
            return 0

        self.launch = mock(first_token, "launch", side_effect=worker)

    def run_case(self):
        job.observe(["worker"], self.output, {}, "a" * 40, 420)
        return json.loads((self.output / "resources.json").read_text())

    def test_subthreshold_swap_flagged_and_phase_checked_after_teardown(self):
        result = self.run_case()
        self.assertEqual(self.events, ["baseline", "worker", "poll", "reaped", "terminal"])
        self.monitor.assert_called_once_with("correctness", 420_000_001_000)
        self.validate.assert_called_once_with(b"raw")
        self.assertTrue(result["flagged"])
        self.assertEqual(result["swap_bytes"], 16384)
        self.assertIn("Flagged", self.stderr.getvalue())

    def test_baseline_failure_collects_terminal_without_worker(self):
        self.probe.start.side_effect = ValueError("critical")
        with self.assertRaisesRegex(ValueError, "critical"):
            self.run_case()
        self.launch.assert_not_called()
        self.probe.finish.assert_called_once()
        self.validate.assert_not_called()

    def test_stale_baseline_stops_before_spawn(self):
        self.monitor.return_value.check_time.side_effect = ValueError("stale")
        with self.assertRaisesRegex(ValueError, "stale"):
            self.run_case()
        self.launch.assert_not_called()
        self.probe.finish.assert_called_once()

    def test_spawn_and_terminal_failures_are_both_preserved(self):
        self.launch.side_effect = OSError("spawn failed")
        self.probe.finish.side_effect = ValueError("terminal failed")
        with self.assertRaisesRegex(ValueError, "terminal failed"):
            self.run_case()
        result = json.loads((self.output / "resources.json").read_text())
        self.assertEqual(result["primary_error"], "spawn failed")
        self.assertEqual(result["error"], "terminal failed")
        self.assertIsNone(result["worker_exit_status"])
        self.validate.assert_not_called()

    def test_log_open_and_terminal_failures_are_both_preserved(self):
        (self.output / "worker.log").touch()
        self.probe.finish.side_effect = ValueError("terminal failed")
        with self.assertRaisesRegex(ValueError, "terminal failed"):
            self.run_case()
        result = json.loads((self.output / "resources.json").read_text())
        self.assertIn("worker.log", result["primary_error"])
        self.assertEqual(result["error"], "terminal failed")
        self.launch.assert_not_called()

    def test_aborted_worker_records_status_before_terminal_failure(self):
        self.launch.side_effect = first_token.ProcessStopped("probe", -9)
        self.probe.finish.side_effect = ValueError("latched")
        with self.assertRaisesRegex(ValueError, "latched"):
            self.run_case()
        result = json.loads((self.output / "resources.json").read_text())
        self.assertEqual(result["worker_exit_status"], -9)
        self.assertTrue(result["flagged"])
        self.validate.assert_not_called()

    def test_wrong_phase_identity_or_pool_stops_before_comparison(self):
        for key, value in (("commit", "b" * 40), ("pid", 35), ("page_bytes", 4096), ("pool", True)):
            with self.subTest(key=key), patch.dict(self.header, {key: value}):
                self.output = self.output / key
                self.output.mkdir()
                with self.assertRaisesRegex(ValueError, "phase header"):
                    self.run_case()

    def test_critical_phase_stops_even_after_successful_worker(self):
        self.validate.return_value = self.header, [{"pressure_level": 4}]
        with self.assertRaisesRegex(ValueError, "critical pressure"):
            self.run_case()
        self.probe.finish.assert_called_once()

    def test_prospective_cli_contract(self):
        with patch.object(job.all_layers, "capture") as capture:
            job.main()
        args, kwargs = capture.call_args
        self.assertEqual(args[1:3], ("inspect::joined_zero::observed_layer_sequence", "TETANUS_OBSERVATION"))
        self.assertEqual(args[4]["tokens"], [0, 42, 42])
        self.assertEqual(kwargs, dict(require_cpu=False, build_timeout=120, worker_timeout=420,
                                      observer=job.observe))


class WorkerExitTests(unittest.TestCase):
    def test_nonzero_exit_overrides_complete_phase_receipt(self):
        # A failure after the final row need not be visible in the phase schema.
        # Run a real child through the CLI and launcher with synthetic counters.
        import host_probe
        from test_phase_v1 import receipt

        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as stack:
            root = Path(directory).resolve()
            output = root / "runs" / "case"
            header, rows = receipt()
            worker = root / "worker"
            worker.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, pathlib\n"
                f"header = {header!r}\n"
                "header.update(pid=os.getpid(), commit=os.environ['TETANUS_PHASE_COMMIT'])\n"
                "path = pathlib.Path(os.environ['TETANUS_PHASE_LOG'])\n"
                f"rows = {rows!r}\n"
                "path.write_text(''.join(json.dumps(row) + '\\n' for row in [header, *rows]))\n"
                "raise SystemExit(17)\n"
            )
            worker.chmod(0o700)

            def capture(prefix, command, deadline):
                if command == host_probe.PRESSURE:
                    return b"1\n"
                self.assertEqual(command, host_probe.VM)
                return b"Mach Virtual Memory Statistics: (page size of 16384 bytes)\nSwapouts: 7.\n"

            mock = stack.enter_context
            mock(contextlib.redirect_stderr(io.StringIO()))
            mock(patch.object(sys, "argv", ["sequence_observation", "--released", "--output-dir",
                                            str(output), "--reference", "trace",
                                            "--reference-verification", "receipt"]))
            mock(patch.object(sys, "platform", "darwin"))
            mock(patch.object(job.all_layers.platform, "machine", return_value="arm64"))
            mock(patch.object(job.all_layers.platform, "platform", return_value="synthetic"))
            mock(patch.object(first_token, "ROOT", root))
            mock(patch.object(subprocess, "check_output", side_effect=lambda command, **kw:
                              header["commit"] if command[1] == "rev-parse" else ""))
            mock(patch.object(first_token, "executable", return_value=([], worker, "synthetic")))
            archives = mock(patch.object(job.layer_sequence_compare, "load_archives")).return_value
            archives.model, archives.hashes = {}, {}
            compare = mock(patch.object(job.layer_sequence_compare, "compare"))
            mock(patch.object(host_probe, "_capture", side_effect=capture))

            with self.assertRaises(SystemExit) as stopped:
                job.main()
            self.assertEqual(stopped.exception.code, 1)
            resources = json.loads((output / "resources.json").read_text())
            self.assertEqual(resources["worker_exit_status"], 17)
            terminal = json.loads((output / "host" / "status.json").read_text())
            self.assertTrue(terminal["terminal"])
            self.assertIsNone(terminal["error"])
            header["pid"] = resources["worker_pid"]
            self.assertEqual(len(rows), 23)
            self.assertEqual(job.phase_v1.validate((output / "phases.jsonl").read_bytes()), (header, rows))
            compare.assert_not_called()
            self.assertFalse((output / "comparison.json").exists())


class CheckoutTests(unittest.TestCase):
    def test_invalid_commit_or_dirty_checkout_stops(self):
        for values in (["short"], ["a" * 40, "?? input"]):
            with patch.object(subprocess, "check_output", side_effect=values), self.assertRaises(ValueError):
                job.all_layers.clean_commit(Path("."))


class PollTests(unittest.TestCase):
    def test_wait_between_polls_is_bounded(self):
        with patch.object(subprocess, "Popen") as popen:
            child = popen.return_value
            child.wait.side_effect = [subprocess.TimeoutExpired("worker", 0.1), 0]
            polls = []
            first_token.launch(["worker"], 420, lambda: None, poll_worker=polls.append)
            self.assertEqual(polls, [child.pid, child.pid])
            for call in child.wait.call_args_list:
                self.assertLessEqual(call.kwargs["timeout"], 0.1)


if __name__ == "__main__":
    unittest.main()
