import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import first_token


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

    def test_after_observations_survive_worker_failure(self):
        with tempfile.TemporaryDirectory() as local:
            output = Path(local)
            with patch.object(first_token, "swap_snapshot", side_effect=[(16384, 1), (16384, 2)]) as swap:
                with patch.object(first_token, "pressure_snapshot", side_effect=[30, 9]) as pressure:
                    with patch.object(first_token.subprocess, "run",
                                      side_effect=subprocess.CalledProcessError(1, "worker")):
                        with self.assertRaisesRegex(ValueError, "swap-outs increased"):
                            first_token.observed_run(["worker"], output, {})
            self.assertEqual(swap.call_count, 2)
            self.assertEqual(pressure.call_count, 2)
            metrics = json.loads((output / "resources.json").read_text())
            self.assertEqual(metrics["swapout_delta_pages"], 1)
            self.assertEqual(metrics["memory_free_after"], 9)


if __name__ == "__main__":
    unittest.main()
