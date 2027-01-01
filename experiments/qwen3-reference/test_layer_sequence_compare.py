import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import first_token
import layer_sequence_compare as seq
import run_gguf


class SequenceComparison(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.paths = root / "ref", root / "proof"
        self.metal = root / "metal"
        for edit in (patch.object(seq, "RECEIPT", root / "receipt"),
                     patch.dict(seq.WIDTHS, {key: 2 for key in seq.WIDTHS}),
                     patch.dict(seq.ACTIVATION_WIDTHS, {key: 2 for key in seq.ACTIVATION_WIDTHS}),
                     patch.object(run_gguf, "VOCAB", 2)):
            edit.start()
            self.addCleanup(edit.stop)
        model = seq.pin()
        self.proof = dict(verified_model={k: model[k] for k in ("repo", "revision", "filename", "sha256")},
                          torch="synthetic")
        self.ref = dict(tokens=list(seq.TOKENS), logits=[[0, 1], [2, 0], [0, 3]],
                        activations={key: [[0, 0] for _ in seq.TOKENS] for key in seq.ACTIVATION_WIDTHS})
        self.traces = {
            part: dict(tokens=list(seq.TOKENS), precision=seq.PRECISION, model_sha256=model["sha256"],
                       logits=[[0, 1], [2, 0], [0, 4]],
                       activations={key: [[0, 0] for _ in seq.TOKENS] for key in seq.WIDTHS if key != "logits"})
            for part in seq.PARTITIONS
        }
        self.write_reference()
        self.archives = seq.load_archives(*self.paths)

    def write_reference(self):
        ref, proof = self.paths
        ref.write_text(json.dumps(self.ref))
        proof.write_text(json.dumps(self.proof))
        seq.RECEIPT.write_text(json.dumps(dict(
            model=seq.pin(), row_widths=seq.WIDTHS, reference_precision="f64", reference_torch="synthetic",
            reference_trace_sha256=first_token.file_sha256(ref),
            reference_verification_sha256=first_token.file_sha256(proof))))

    def compare(self):
        self.metal.write_text(json.dumps(self.traces))
        return seq.compare(self.archives, self.metal)

    def test_positions_are_distinct_and_use_recovered_f32(self):
        for trace in self.traces.values():
            trace["activations"]["027.residual"][1][0] = 0.1
        self.traces["3"]["activations"]["027.residual"][1][0] = 0.10000000149011612
        result = self.compare()
        self.assertEqual(result["parity"], "Unchecked")
        rows = [p["metal_vs_f64"] for p in result["positions"]]
        self.assertEqual([r["logits"]["max_abs"] for r in rows], [0, 0, 1])
        self.assertEqual(rows[1]["027.residual"]["max_abs"], 0.10000000149011612)
        self.assertEqual(result["hashes"]["metal_trace_sha256"], first_token.file_sha256(self.metal))

    def test_signed_zero_and_final_logit_mismatch(self):
        self.traces["1+2"]["activations"]["000.residual"][2][1] = -0.0
        with self.assertRaisesRegex(ValueError, "F32 bits"):
            self.compare()
        self.traces["1+2"]["activations"]["000.residual"][2][1] = 0
        self.traces["2+1"]["logits"][2][-1] += 2**-21
        with self.assertRaisesRegex(ValueError, "logits.*F32 bits"):
            self.compare()

    def test_wrong_shapes_provenance_and_precision(self):
        for key, value in [("tokens", [False, 42, 42]), ("precision", "f64"),
                           ("model_sha256", "bad"), ("activations", {}), ("logits", [[0, 1]]),
                           ("logits", [[0, 1], [2, 0], [0, 1e39]])]:
            with patch.dict(self.traces["3"], {key: value}), self.assertRaises(ValueError):
                self.compare()
        self.traces.pop("1+1+1")
        with self.assertRaises(ValueError):
            self.compare()

    def test_archive_bytes_and_unused_late_rows(self):
        for path in self.paths:
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "digest"):
                seq.load_archives(*self.paths)
            path.write_bytes(original)
        self.ref["activations"]["027.k_norm"][2][1] = float("inf")
        self.write_reference()
        with self.assertRaisesRegex(ValueError, "finite"):
            seq.load_archives(*self.paths)


if __name__ == "__main__":
    unittest.main()
