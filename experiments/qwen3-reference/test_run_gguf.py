"""Guard the registered experiment against agreement on incomplete traces."""

import json
from pathlib import Path
import tempfile
import unittest

from run_gguf import compare


TOKENS = [0, 42, 42]


def complete_trace():
    layer_shapes = {"q_norm": 2048, "k_norm": 1024, "q_rope": 2048, "k_rope": 1024,
                    "attention": 2048, "residual": 2048}
    activations = {
        f"{layer:03d}.{name}": [[0.0] * width] * len(TOKENS)
        for layer in (0, 13, 27)
        for name, width in layer_shapes.items()
    }
    activations["final_norm"] = [[0.0] * 2048] * len(TOKENS)
    return {"tokens": TOKENS, "activations": activations, "logits": [[0.0] * 151936] * len(TOKENS)}


class RegisteredParity(unittest.TestCase):
    def run_comparison(self, oracle, rust):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            oracle_path, rust_path = root / "oracle.json", root / "rust.json"
            oracle_path.write_text(json.dumps(oracle))
            rust_path.write_text(json.dumps(rust))
            return compare(root, "calibration", oracle_path, rust_path, 1e-8, 1e-8)

    def test_jointly_incomplete_traces_cannot_pass(self):
        incomplete = {"tokens": [1], "activations": {"final_norm": [[0.0]]}, "logits": [[0.0] * 10]}
        with self.assertRaisesRegex(ValueError, "registered calibration token IDs"):
            self.run_comparison(incomplete, incomplete)

    def test_each_trace_must_cover_the_registered_matrices_and_widths(self):
        trace = complete_trace()
        with self.assertRaisesRegex(ValueError, "rust.json: expected all registered activation"):
            truncated = {**trace, "activations": {"final_norm": trace["activations"]["final_norm"]}}
            self.run_comparison(trace, truncated)

        for name in ("000.q_rope", "013.k_rope", "027.residual"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, f"expected {name} shape"):
                narrow = {**trace, "activations": {**trace["activations"], name: [[0.0]] * 3}}
                self.run_comparison(narrow, narrow)

        with self.assertRaisesRegex(ValueError, "logits shape 3 × 151936"):
            narrow = {**trace, "logits": [[0.0] * 10] * 3}
            self.run_comparison(narrow, narrow)

    def test_complete_registered_traces_pass(self):
        trace = complete_trace()
        result = self.run_comparison(trace, trace)
        self.assertTrue(result["passed"])
        self.assertEqual(len(result["activations"]), 19)
        self.assertEqual([row["top_k_overlap"] for row in result["rankings"]], [10, 10, 10])


if __name__ == "__main__":
    unittest.main()
