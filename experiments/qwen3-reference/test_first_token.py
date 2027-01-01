import hashlib
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import first_token
from test_run_gguf import complete_trace


class FirstTokenCaptureTests(unittest.TestCase):
    def test_file_digest_streams_on_system_python(self):
        with tempfile.TemporaryDirectory() as local:
            path = Path(local) / "fixture"
            value = b"abcdefgh" * (1024 * 128 + 1)
            path.write_bytes(value)
            self.assertEqual(first_token.file_sha256(path), hashlib.sha256(value).hexdigest())

    def test_candidate_requires_complete_finite_rows_and_pinned_provenance(self):
        expected = {"sha256": "pin"}
        with patch.object(first_token, "WIDTHS", {"000.residual": 2, "final_norm": 2, "logits": 3}):
            for mutation in [
                lambda trace: trace["activations"].pop("000.residual"),
                lambda trace: trace["logits"][0].pop(),
                lambda trace: trace["logits"][0].__setitem__(0, float("nan")),
                lambda trace: trace.__setitem__("tokens", [False]),
                lambda trace: trace.__setitem__("model_sha256", "wrong"),
                lambda trace: trace.__setitem__("precision", "f64"),
            ]:
                trace = dict(tokens=[0], model_sha256="pin", precision=first_token.PRECISION,
                             activations={"000.residual": [[1, 2]], "final_norm": [[3, 4]]},
                             logits=[[1, 2, 3]])
                self.assertIn("logits", first_token.validated_rows(trace, expected))
                mutation(trace)
                with self.assertRaises(ValueError):
                    first_token.validated_rows(trace, expected)

    def test_reference_provenance_fails_before_opening_trace(self):
        model = {"repo": "example", "revision": "pin", "filename": "model.gguf", "sha256": "pin"}
        with tempfile.TemporaryDirectory() as local:
            verification = Path(local) / "verification.json"
            verification.write_text(json.dumps({"verified_model": {**model, "sha256": "wrong"}, "torch": "v"}))
            with self.assertRaisesRegex(ValueError, "verification"):
                first_token.reference_rows(Path(local) / "missing.json", verification, model)

    def test_full_reference_preflight_rejects_invalid_rows_before_worker(self):
        model = {"repo": "example", "revision": "pin", "filename": "model.gguf", "sha256": "pin"}
        with tempfile.TemporaryDirectory() as local:
            root = Path(local)
            verification = root / "verification.json"
            verification.write_text(json.dumps({"verified_model": model, "torch": "v"}))
            ref = root / "archive.json"
            trace = complete_trace()
            ref.write_text(json.dumps(trace))
            rows, hashes = first_token.reference_rows(ref, verification, model)
            self.assertEqual(set(rows), set(first_token.WIDTHS))
            self.assertEqual(hashes["reference_sha256"], hashlib.sha256(ref.read_bytes()).hexdigest())
            self.assertEqual(hashes["reference_verification_sha256"],
                             hashlib.sha256(verification.read_bytes()).hexdigest())
            args = ["first_token", "--released", "--output-dir", str(root / "runs" / "fixture"),
                    "--reference", str(ref), "--reference-verification", str(verification)]
            # complete_trace shares equal rows. Replace the first row before mutation.
            for name, value in [("000.residual", float("nan")), ("logits", True)]:
                with self.subTest(name=name):
                    matrix = trace["logits"] if name == "logits" else trace["activations"][name]
                    matrix[0] = matrix[0].copy()
                    matrix[0][0] = value
                    ref.write_text(json.dumps(trace))
                    with patch.object(first_token, "ROOT", root), patch.object(first_token, "pin", return_value=model):
                        with patch.object(sys, "argv", args), patch.object(sys, "platform", "darwin"):
                            with patch.object(first_token.platform, "machine", return_value="arm64"):
                                with patch.object(first_token, "executable") as build:
                                    with patch.object(first_token, "observed_run") as worker:
                                        with patch.object(sys, "stderr"):
                                            with self.assertRaises(SystemExit):
                                                first_token.main()
                                        build.assert_not_called()
                                        worker.assert_not_called()
                    matrix[0][0] = 0.0

    def test_after_observations_survive_worker_failure(self):
        with tempfile.TemporaryDirectory() as local:
            output = Path(local)
            with patch.object(first_token, "swap_snapshot", side_effect=[(16384, 1), (16384, 2)]) as swap:
                with patch.object(first_token, "pressure_snapshot", side_effect=[30, 9]) as pressure:
                    with patch.object(first_token, "launch",
                                      side_effect=subprocess.CalledProcessError(1, "worker")):
                        with self.assertRaisesRegex(ValueError, "swap-outs increased"):
                            first_token.observed_run(["worker"], output, {})
            self.assertEqual(swap.call_count, 2)
            self.assertEqual(pressure.call_count, 2)
            metrics = json.loads((output / "resources.json").read_text())
            self.assertEqual(metrics["swapout_delta_pages"], 1)
            self.assertEqual(metrics["memory_free_after"], 9)
            self.assertEqual(metrics["worker_exit_status"], 1)
            self.assertIn("worker", metrics["worker_error"])
            self.assertEqual(len(metrics["errors"]), 2)

    def test_timed_out_worker_keeps_post_run_telemetry(self):
        with tempfile.TemporaryDirectory() as local:
            output = Path(local)
            with (patch.object(first_token, "swap_snapshot", side_effect=[(16384, 1)] * 2),
                  patch.object(first_token, "pressure_snapshot", return_value=50),
                  patch.object(first_token, "launch", side_effect=first_token.ProcessStopped(
                      "deadline exceeded", -signal.SIGKILL))):
                with self.assertRaisesRegex(first_token.ProcessStopped, "deadline exceeded"):
                    first_token.observed_run(["worker"], output, {})
            metrics = json.loads((output / "resources.json").read_text())
            self.assertEqual(metrics["worker_exit_status"], -signal.SIGKILL)
            self.assertEqual(metrics["worker_error"], "deadline exceeded")
            self.assertEqual(metrics["swapout_delta_pages"], 0)
            self.assertEqual(metrics["memory_free_after"], 50)

    def test_timeout_and_signal_during_creation_kill_the_entire_group(self):
        script = "import subprocess, sys, time; " \
                 "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); " \
                 "print('ready', flush=True); time.sleep(30)"
        real_popen = subprocess.Popen
        for signum in (None, signal.SIGTERM, signal.SIGINT, "probe"):
            with self.subTest(signum=signum):
                child = None

                # The descendant inherits the pipe. EOF proves both processes
                # closed their writers, even if an orphan is briefly a zombie.
                read_fd, write_fd = os.pipe()
                with os.fdopen(read_fd, "rb", buffering=0) as reader, os.fdopen(write_fd, "wb") as writer:
                    def start_ready(*args, **kwargs):
                        nonlocal child
                        child = real_popen(*args, **kwargs)
                        writer.close()
                        if not select.select([reader], [], [], 5)[0] or reader.readline() != b"ready\n":
                            raise AssertionError("synthetic child did not start")
                        if signum not in (None, "probe"):
                            os.kill(os.getpid(), signum)
                        return child

                    def abort_probe(pid):
                        self.assertEqual(pid, child.pid)
                        raise ValueError("telemetry abort")

                    try:
                        with (first_token.termination_guard() as check_stop,
                              patch.object(first_token.subprocess, "Popen", side_effect=start_ready)):
                            with self.assertRaisesRegex(first_token.ProcessStopped,
                                                        "telemetry abort" if signum == "probe" else
                                                        signum.name if signum else "timed out") as raised:
                                first_token.launch([sys.executable, "-c", script],
                                                   0 if signum is None else 5, check_stop, stdout=writer,
                                                   poll_worker=abort_probe if signum == "probe" else None)
                        self.assertEqual(raised.exception.returncode, -signal.SIGKILL)
                        self.assertTrue(select.select([reader], [], [], 5)[0], "descendant held pipe open")
                        self.assertEqual(reader.read(1), b"")
                    finally:
                        if child is not None:
                            try:
                                os.killpg(child.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                            child.wait()



if __name__ == "__main__":
    unittest.main()
