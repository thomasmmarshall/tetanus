import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import citation_telemetry as telemetry
import pilot


class TelemetryTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.row = dict(family=1, world="a", guide=False, worksheet=False)

    def test_manifest_failure_prevents_server_start(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "qwen3-4b.gguf"
            path.write_bytes(b"wrong")
            entry = (*telemetry.MODEL_ENTRY[:4], str(path.stat().st_size),
                     hashlib.sha256(b"right").hexdigest())
            with patch.dict(pilot.os.environ, TETANUS_MODELS_DIR=directory), \
                    patch.object(pilot.Path, "read_text", return_value=" ".join(entry)), \
                    patch.object(pilot.sp, "Popen") as launch:
                with self.assertRaisesRegex(ValueError, "manifest mismatch"):
                    with pilot.server("qwen3-4b", verified=telemetry.verify_manifest(self.events.append)):
                        self.fail("invalid model was launched")
                self.assertEqual(self.events, [])
                launch.assert_not_called()

                path.write_bytes(b"right")
                with self.assertRaisesRegex(ValueError, "citation registration"):
                    with pilot.server("qwen3-4b", verified=telemetry.verify_manifest(self.events.append)):
                        self.fail("unregistered model was launched")
                self.assertEqual(self.events, [])
                launch.assert_not_called()

    def test_registered_manifest_and_controls(self):
        lock = Path(__file__).resolve().parents[1] / "baseline-models.lock"
        entries = (tuple(line.split()) for line in lock.read_text().splitlines())
        entry = next(row for row in entries if row[0] == telemetry.MODEL_ENTRY[0])
        telemetry.verify_manifest(self.events.append)(entry)
        details = dict(runner_commit="a" * 40, hardware="Apple M2 8 GB", os_version="macOS",
                       build_flags="--locked, debug", backend_version="llama.cpp 13368",
                       python_version="3.9.6", settings=dict(telemetry.SETTINGS))
        telemetry.record_provenance(self.events.append, **details)
        self.assertEqual(self.events[0]["size_bytes"], 2497281120)
        self.assertEqual(self.events[0]["event"], "manifest_verified")
        self.assertEqual(self.events[1]["settings"], telemetry.SETTINGS)
        for key, value in [("thinking", 0), ("slots", 2), ("episodes", 57)]:
            details["settings"] = dict(telemetry.SETTINGS, **{key: value})
            with self.assertRaisesRegex(ValueError, "execution settings"):
                telemetry.record_provenance(self.events.append, **details)
        self.assertEqual(len(self.events), 2)

    def test_vm_stat_parser_requires_one_sample(self):
        header = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        sample = header + "Pageouts: 99.\nSwapouts:  42.\n"
        with patch.object(telemetry.subprocess, "check_output", return_value=sample):
            self.assertEqual(telemetry.read_swap(), telemetry.SwapSample(42, 16384))
        for invalid in [header, sample + sample, sample.replace("42.", "-1.")]:
            with patch.object(telemetry.subprocess, "check_output", return_value=invalid):
                with self.assertRaisesRegex(ValueError, "vm_stat"):
                    telemetry.read_swap()

    def test_nested_windows_capture_zero_and_increase(self):
        samples = iter(telemetry.SwapSample(pages, 16384) for pages in [1, 2, 2, 9])
        with telemetry.process_swap(self.events.append, sample=samples.__next__):
            with telemetry.episode_swap(self.row, self.events.append, sample=samples.__next__):
                self.assertNotIn("swap_pages", self.row)
        episode, process = self.events
        self.assertEqual(self.row["swap_pages"], 0)
        self.assertIs(self.row["swap_increased"], False)
        self.assertEqual(episode["episode"], dict(family=1, world="a", guide=False, worksheet=False))
        self.assertEqual(process["page_size_bytes"], 16384)
        self.assertEqual(process["swap_pages"], 8)
        self.assertIs(process["swap_increased"], True)

    def test_abort_preserves_original_error_and_records_final_sample(self):
        samples = iter(telemetry.SwapSample(pages, 16384) for pages in [2, 4])
        with self.assertRaisesRegex(RuntimeError, "infrastructure"):
            with telemetry.episode_swap(self.row, self.events.append, sample=samples.__next__):
                raise RuntimeError("infrastructure")
        self.assertNotIn("swap_pages", self.row)
        self.assertEqual(self.events[0]["status"], "aborted")
        self.assertEqual(self.events[0]["swap_pages"], 2)

    def test_invalid_final_sample_aborts(self):
        for final in [telemetry.SwapSample(9, 16384), telemetry.SwapSample(10, 4096)]:
            samples = iter([telemetry.SwapSample(10, 16384), final])
            with self.assertRaisesRegex(ValueError, "swap counter"):
                with telemetry.process_swap(self.events.append, sample=samples.__next__):
                    pass
            self.assertEqual(self.events[-1]["status"], "aborted")
            self.assertNotIn("swap_pages", self.events[-1])

    def test_missing_sample_prevents_or_preserves_abort(self):
        with patch.object(telemetry, "read_swap", side_effect=OSError("vm_stat failed")) as sample:
            with self.assertRaisesRegex(OSError, "vm_stat failed"):
                with telemetry.process_swap(self.events.append, sample=sample):
                    self.fail("body entered without telemetry")
        self.assertIsNone(self.events[0]["before_pages"])
        self.assertEqual(self.events[0]["status"], "aborted")

        with patch.object(telemetry, "read_swap",
                          side_effect=[telemetry.SwapSample(10, 16384), OSError("vm_stat failed")]) as sample:
            with self.assertRaises(KeyboardInterrupt):
                with telemetry.process_swap(self.events.append, sample=sample):
                    raise KeyboardInterrupt()
        self.assertEqual(self.events[-1]["error_type"], "KeyboardInterrupt")
        self.assertEqual(self.events[-1]["telemetry_error"], "vm_stat failed")


if __name__ == "__main__":
    unittest.main()
