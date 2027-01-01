import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import first_token
import layer_compare as lc
from test_run_gguf import complete_trace


class LayerComparison(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.metal = root / "metal.json"
        self.cpu = root / "cpu.json"
        self.ref = root / "reference.json"
        self.verification = root / "verification.json"
        receipt = patch.object(lc, "RECEIPT", root / "receipt.json")
        receipt.start()
        self.addCleanup(receipt.stop)
        self.model = first_token.pin()

    def trace(self, precision):
        return dict(precision=precision, tokens=[0], model_sha256=self.model["sha256"],
                    activations={name: [[0.] * width] for name, width in first_token.WIDTHS.items()
                                 if name != "logits"},
                    logits=[[0.] * first_token.VOCAB])

    def test_archive_replay_and_independent_candidate_comparisons(self):
        cpu = self.trace(first_token.PRECISION)
        cpu["logits"][0][1] = 2.
        self.cpu.write_text(json.dumps(cpu))
        oracle = complete_trace()
        oracle["logits"][1] = [9.] * first_token.VOCAB
        self.ref.write_text(json.dumps(oracle))
        verified = {key: self.model[key] for key in ("repo", "revision", "filename", "sha256")}
        self.verification.write_text(json.dumps(dict(verified_model=verified, torch="synthetic")))
        zeros = {key: dict(max_abs=0., rms_abs=0.) for key in first_token.WIDTHS}
        zeros["logits"].update(max_abs=2., rms_abs=(4 / first_token.VOCAB)**0.5,
                               candidate_argmax=1, reference_argmax=0)
        receipt = dict(model=self.model, row_widths=first_token.WIDTHS, diagnostics=zeros,
                       candidate_trace_sha256=first_token.file_sha256(self.cpu),
                       reference_trace_sha256=first_token.file_sha256(self.ref),
                       reference_verification_sha256=first_token.file_sha256(self.verification))
        lc.RECEIPT.write_text(json.dumps(receipt))
        paths = self.cpu, self.ref, self.verification
        archives = lc.load_archives(*paths)
        metal = self.trace(lc.PRECISION)
        metal["logits"][0][-1] = 1.
        metal["activations"]["013.residual"][0][-1] = -3.
        self.metal.write_text(json.dumps(metal))
        report = lc.compare(archives, self.metal)
        self.assertEqual(report["parity"], "Unchecked")
        self.assertEqual(report["metal_vs_cpu"]["logits"]["max_abs"], 2.)
        self.assertEqual(report["metal_vs_f64"]["logits"]["max_abs"], 1.)
        self.assertEqual(report["metal_vs_f64"]["logits"]["candidate_argmax"], 151935)
        self.assertEqual(report["metal_vs_cpu"]["013.residual"]["max_abs"], 3.)
        self.assertEqual(report["hashes"]["metal_trace_sha256"],
                         hashlib.sha256(self.metal.read_bytes()).hexdigest())
        for key in ("candidate_trace_sha256", "reference_trace_sha256",
                    "reference_verification_sha256", "diagnostics"):
            lc.RECEIPT.write_text(json.dumps({**receipt, key: "wrong"}))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "digest|replay"):
                lc.load_archives(*paths)

    def test_bad_metal_rows_stop_before_comparison(self):
        archives = lc.Archives(self.model, {}, {}, {}, {})
        for change in [
            lambda t: t.update(precision=first_token.PRECISION),
            lambda t: t.update(tokens=[False]),
            lambda t: t.update(model_sha256="different"),
            lambda t: t["activations"].pop("027.residual"),
            lambda t: t["activations"].update(extra=[[1]]),
            lambda t: t["logits"][0].pop(),
            lambda t: t["logits"][0].__setitem__(-1, float("inf")),
            lambda t: t["logits"][0].__setitem__(-1, 1e39),
        ]:
            trace = self.trace(lc.PRECISION)
            change(trace)
            self.metal.write_text(json.dumps(trace))
            with self.assertRaises(ValueError):
                lc.compare(archives, self.metal)
        self.metal.write_text('{"tokens":[1],"tokens":[0]}')
        with self.assertRaisesRegex(ValueError, "duplicate"):
            lc.compare(archives, self.metal)


if __name__ == "__main__":
    unittest.main()
