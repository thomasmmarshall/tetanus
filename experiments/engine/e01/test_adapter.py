from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
import selectors
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import tempfile

from adapter import capture, completed_requests, placement, projected, read_request, retain_completed, sha256_stream
from check_replay import MANIFEST, read_json, require_match


class AdapterTest(unittest.TestCase):
    def test_projected_receipt(self):
        wanted = projected(read_json(MANIFEST), "pp512")
        layers = "\n".join(f"load_tensors: layer {i} assigned to device MTL0, is_swa = 0"
                           for i in range(29))
        context = ("llama_kv_cache: MTL0 KV buffer size = 56.00 MiB\n"
                   "llama_kv_cache: size = 56.00 MiB, K (f16): 28.00 MiB, V (f16): 28.00 MiB\n"
                   "resolve_fused_ops: Flash Attention enabled\n")
        tokens = wanted["workloads"]["pp512"]["batches"][0]["tokens"]
        rows = ["context 512 512 512 4 4"]
        rows += [f'token {t["id"]} {t["position"]} 0 {int(t["logits"])}' for t in tokens]
        rows += ["batch 0 512", "done 0 100 7 8 16384 1048576 1000 1200 1 1 0 1 555 700000 800000"]
        [(settings, workload, metrics, environment)] = completed_requests("\n".join(rows))
        require_match(wanted["effective"], placement(layers, context), "effective")
        require_match(wanted["workloads"]["pp512"], workload, "pp512")
        require_match(wanted["control"]["workloads"]["pp512"], settings, "control")
        self.assertEqual(metrics["swap_after_pages"] - metrics["swap_before_pages"], 1)
        self.assertEqual(environment["process_id"], 555)
        self.assertFalse(environment["interrupted"])
        self.assertEqual(metrics["phys_footprint_bytes"], 700000)
        self.assertEqual(metrics["peak_phys_footprint_bytes"], 800000)
        prefix = "\ndone_getting_tensors: tensor 'token_embd.weight' (q4_K)"
        fallback = " cannot be used with preferred buffer type CPU_REPACK, using CPU instead"
        self.assertEqual(placement(layers + prefix + " (and 0 others)" + fallback, context),
                         placement(layers, context))
        with self.assertRaisesRegex(ValueError, "unexpected tensor buffer fallback"):
            placement(layers + prefix + " (and 1 others)" + fallback, context)
        with self.assertRaisesRegex(ValueError, "unexpected tensor buffer fallback"):
            placement(layers + prefix.replace("token_embd.weight", "output.weight") +
                      " (and 0 others)" + fallback, context)
        with self.assertRaisesRegex(ValueError, "output_device"):
            require_match(wanted["effective"], placement(layers.replace("28 assigned to device MTL0",
                          "28 assigned to device CPU"), context), "effective")
        with self.assertRaisesRegex(ValueError, "duplicate layer placement"):
            placement(layers + "\n" + layers, context)
        with self.assertRaisesRegex(ValueError, "incomplete request"):
            list(completed_requests("\n".join(rows[:-1])))

    def test_stream_sha256_uses_regular_file_reads(self):
        self.assertEqual(sha256_stream(io.BytesIO(b"abc")),
                         "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")

    def test_incomplete_child_stream_preserves_raw_output(self):
        reading, writing = os.pipe()
        with os.fdopen(reading, "rb", buffering=0) as stdout, os.fdopen(writing, "wb") as sender:
            payload = b"context 512 512 512 4 4\ntoken 11 0 0 0\n"
            sender.write(payload)
            sender.close()
            raw = io.StringIO()
            with selectors.DefaultSelector() as selector:
                selector.register(stdout, selectors.EVENT_READ)
                with self.assertRaisesRegex(ValueError, "without a completed request"):
                    read_request(SimpleNamespace(stdout=stdout), selector, raw)
            self.assertEqual(raw.getvalue(), payload.decode("ascii"))

    def test_completed_failure_retains_swap_and_environment(self):
        failed = {}
        stderr = io.StringIO()
        environment = io.StringIO()
        with redirect_stderr(stderr):
            retain_completed(failed, environment, "pp512",
                             dict(request=0, swap_before_pages=7, swap_after_pages=8),
                             dict(request=0, process_id=11))
        self.assertEqual(failed["swap_after_pages"], 8)
        self.assertIn('"process_id":11', environment.getvalue())
        self.assertIn("swap-outs increased", stderr.getvalue())

    def run_capture_failure(self, samples, error, *, bad_placement=False):
        manifest = read_json(MANIFEST)
        manifest["model"]["bytes"] = 3
        manifest["model"]["sha256"] = sha256_stream(io.BytesIO(b"abc"))
        # Keep this transport fixture well below the portable PIPE_BUF floor.
        manifest["workloads"]["pp512"].update(tokens=2, batch_width=2)
        gates = []
        tokens = projected(manifest, "pp512")["workloads"]["pp512"]["batches"][0]["tokens"]
        submitted = "".join(f'token {t["id"]} {t["position"]} 0 {int(t["logits"])}\n' for t in tokens)

        class FakeProcess:
            def __init__(self, argv, *, stderr, pass_fds, **kwargs):
                reading, writing = os.pipe()
                self.stdout = os.fdopen(reading, "rb", buffering=0)
                self.writer = os.fdopen(writing, "wb", buffering=0)
                self.gate = pass_fds[0]
                for index in range(29):
                    device = "CPU" if bad_placement and index == 28 else "MTL0"
                    stderr.write(f"load_tensors: layer {index} assigned to device {device}, is_swa = 0\n")
                stderr.write("E01 REQUEST 0\n"
                             "llama_kv_cache: MTL0 KV buffer size = 56 MiB\n"
                             "llama_kv_cache: size = 56 MiB, K (f16): 28 MiB, V (f16): 28 MiB\n"
                             "resolve_fused_ops: Flash Attention enabled\n")
                stderr.flush()
                payload = ("context 512 512 512 4 4\n" + submitted + "batch 0 2\n"
                           "done 0 100 7 8 16384 1048576 1000 1200 1 1 0 1 555 700000 800000\n")
                assert len(payload) <= 512, "fake child must fit the portable pipe write bound"
                self.writer.write(payload.encode("ascii"))

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self.stdout.close()
                self.writer.close()

            def poll(self):
                return None

            def kill(self):
                os.set_blocking(self.gate, False)
                gates.append(os.read(self.gate, 2))

        def fake_compile(exe, revision):
            exe.with_suffix(".build.json").write_text("{}")
            return 13368, revision

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "model"
            model.write_bytes(b"abc")
            args = SimpleNamespace(workload="pp512", directory=root / "capture", model=model, requests=2)
            with patch("adapter.read_json", return_value=manifest), patch(
                "adapter.compile_adapter", side_effect=fake_compile
            ), patch("adapter.swap_sample", side_effect=samples), patch(
                "adapter.sp.Popen", FakeProcess
            ), redirect_stderr(io.StringIO()) as diagnostic:
                with self.assertRaisesRegex(ValueError, error):
                    capture(args)
            self.assertIn("request 0: swap-outs increased", diagnostic.getvalue())
            self.assertEqual(gates, [b"g"])
            directory = args.directory
            rows = [json.loads(line) for line in (directory / "requests.jsonl").read_text().splitlines()]
            self.assertIn('"process_id":555', (directory / "environment.jsonl").read_text())
            self.assertEqual(rows[-1]["status"], "failed")
            return rows, diagnostic.getvalue(), (directory / "receipt-0.json").exists()

    def test_rejected_placement_preserves_distinct_swap_brackets(self):
        rows, diagnostic, receipt = self.run_capture_failure(
            [(2, 16384), (10, 16384)], "effective.output_device", bad_placement=True
        )
        self.assertEqual((rows[0]["swap_before_pages"], rows[0]["swap_after_pages"]), (7, 8))
        self.assertEqual((rows[0]["outer_swap_before_pages"], rows[0]["outer_swap_after_pages"]), (2, 10))
        self.assertIn("request 0: outer swap-outs increased", diagnostic)
        self.assertFalse(receipt)

    def test_missing_or_inconsistent_outer_sample_stops_before_next_gate(self):
        for sample, error in [
            (ValueError("missing sample"), "outer swap sampling failed"),
            ((10, 4096), "outer swap sampling failed"),
            ((7, 16384), "does not encompass native counters"),
        ]:
            with self.subTest(sample=sample):
                rows, _, receipt = self.run_capture_failure([(2, 16384), sample], error)
                self.assertEqual((rows[0]["swap_before_pages"], rows[0]["swap_after_pages"]), (7, 8))
                self.assertFalse(receipt)

    def test_later_opening_sample_failure_has_no_previous_counters(self):
        rows, _, receipt = self.run_capture_failure(
            [(2, 16384), (10, 16384), ValueError("second open failed")], "second open failed"
        )
        self.assertTrue(receipt)
        self.assertEqual(rows[0]["status"], "ok")
        self.assertEqual(rows[1]["request"], 1)
        self.assertFalse(any("swap" in key for key in rows[1]))


if __name__ == "__main__":
    unittest.main()
