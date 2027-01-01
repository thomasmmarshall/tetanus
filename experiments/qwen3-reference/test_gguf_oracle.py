"""Comparator regressions and an optional GGML/PyTorch synthetic integration check."""

from copy import deepcopy
import math
import os
from pathlib import Path
import struct
import tempfile
import unittest

from gguf_oracle import Gguf, compare, forward
from run_gguf import FIXTURES


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.reference = {
            "tokens": [2, 1],
            "activations": {"000.q_norm": [[2.0, 3.0], [5.0, 7.0]], "final_norm": [[1.5], [2.5]]},
            "logits": [[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]],
        }
        self.candidate = deepcopy(self.reference)

    def compare(self, logit_atol=1e-8):
        return compare(self.reference, self.candidate, 1e-8, logit_atol, 2, 1.0)

    def test_identical_trace(self):
        report = self.compare()
        self.assertTrue(report["passed"])
        self.assertEqual(report["logits"]["rms_abs"], 0)
        self.assertEqual(report["rankings"][0]["expected_argmax"], 2)
        self.assertEqual(report["rankings"][1]["top_k_overlap"], 2)

    def test_planted_activation_error(self):
        self.candidate["activations"]["000.q_norm"][1][0] += 0.5
        report = self.compare()
        self.assertFalse(report["passed"])
        self.assertEqual(report["failures"], ["000.q_norm"])
        stats = report["activations"]["000.q_norm"]
        self.assertEqual(stats["worst_index"], [1, 0])
        self.assertEqual(stats["max_abs"], 0.5)
        self.assertEqual(stats["rms_abs"], 0.25)

    def test_planted_nonwinning_logit_error(self):
        self.candidate["logits"][0][0] += 0.25
        report = self.compare()
        self.assertEqual(report["failures"], ["logits"])
        self.assertEqual(report["rankings"][0]["expected_argmax"], report["rankings"][0]["actual_argmax"])

    def test_top_k_and_argmax_are_independent_of_absolute_threshold(self):
        self.candidate["logits"][0][0] = 4.0
        self.assertEqual(self.compare(logit_atol=4.0)["failures"],
                         ["argmax at position 0", "top-2 overlap at position 0"])

    def test_missing_features_and_nonfinite_values_fail(self):
        self.candidate["logits"][1].pop()
        with self.assertRaisesRegex(ValueError, "logits: invalid token-row shape"):
            self.compare()
        self.candidate["logits"][1].append(float("nan"))
        with self.assertRaisesRegex(ValueError, "logits: non-finite"):
            self.compare()

    def test_wrong_fixture_and_missing_checkpoint_fail(self):
        self.candidate["tokens"].reverse()
        with self.assertRaisesRegex(ValueError, "token IDs"):
            self.compare()
        self.candidate["tokens"].reverse()
        self.candidate["activations"].pop("000.q_norm")
        with self.assertRaisesRegex(ValueError, "activation names"):
            self.compare()


    def test_relative_allowance_is_coordinate_specific(self):
        expected = {**self.reference, "activations": {"probe": [[0.0, 100.0], [0.0, -100.0]]}}
        candidate = {**self.reference, "activations": {"probe": [[0.0, 100.5], [0.02, -100.5]]}}
        report = compare(expected, candidate, 0.01, 0.01, 2, 1.0, activation_rtol=0.01)
        stats = report["activations"]["probe"]
        self.assertEqual(stats["worst_index"], [0, 1])
        self.assertEqual(stats["first_outside_bound"], [1, 0])
        self.assertEqual(report["failures"], ["probe"])
        candidate["activations"]["probe"][1][0] = 0.01
        self.assertTrue(compare(expected, candidate, 0.01, 0.01, 2, 1.0, activation_rtol=0.01)["passed"])

    def test_invalid_bounds_fail(self):
        for value in (-1.0, float("inf"), float("nan")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "tolerances"):
                compare(self.reference, self.candidate, 1e-8, 1e-8, 2, 1.0, logit_rtol=value)


def reference_trace(tokens):
    # W[1,0] = [3,4]. The vector has norm 5, so RMS scaling is sqrt(2)/5.
    q = [0.848528137423857, 1.131370849898476]
    activations = {"000.q_norm": [q * 4 for _ in tokens], "000.q_rope": [], "000.attention": []}
    cumulative = 0
    for position, token in enumerate(tokens):
        # A planar rotation is multiplication by exp(i × position).
        rotation = complex(math.cos(position), math.sin(position))
        rotated = complex(*q) * rotation
        activations["000.q_rope"].append([rotated.real, rotated.imag] * 4)
        # Zero keys give equal attention over the causal prefix.
        cumulative += token % 7
        prefix_mean = cumulative / (position + 1)
        activations["000.attention"].append([prefix_mean, prefix_mean, prefix_mean + 8, prefix_mean + 8])
    return {"tokens": list(tokens), "activations": activations, "logits": [[-1.0, 1.0] for _ in tokens]}


def candidate_trace(tokens, *, transpose=False, position_offset=0, modulo_grouping=False, single=False):
    weights = ((3.0, 1.0), (4.0, 2.0))
    if transpose:
        weights = tuple(zip(*weights))
    inputs = (1.0, 0.0)
    query = [sum(weight * value for weight, value in zip(row, inputs)) for row in weights]
    rms = math.sqrt(sum(value * value for value in query) / 2)
    left, right = (value / rms for value in query)
    activations = {"000.q_norm": [], "000.q_rope": [], "000.attention": []}
    cache = []
    for position, token in enumerate(tokens):
        activations["000.q_norm"].append([left, right] * 4)
        cos = math.cos(position + position_offset)
        sin = math.sin(position + position_offset)
        activations["000.q_rope"].append([left * cos - right * sin, left * sin + right * cos] * 4)
        cache.append((token % 7, token % 7 + 8))
        heads = (head % 2 if modulo_grouping else head // 2 for head in range(4))
        activations["000.attention"].append([sum(row[head] for row in cache) / len(cache) for head in heads])
    if single:
        for name, rows in activations.items():
            activations[name] = [list(struct.unpack(f"<{len(row)}f", struct.pack(f"<{len(row)}f", *row)))
                                 for row in rows]
    return {"tokens": list(tokens), "activations": activations, "logits": [[-1.0, 1.0] for _ in tokens]}


class SyntheticStageControls(unittest.TestCase):
    def test_shape_preserving_faults_fail_at_registered_stage(self):
        controls = [
            ({}, []),
            ({"transpose": True}, ["000.q_norm", "000.q_rope"]),
            ({"position_offset": 1}, ["000.q_rope"]),
            ({"modulo_grouping": True}, ["000.attention"]),
        ]
        for fixture, tokens in FIXTURES.items():
            expected = reference_trace(tokens)
            for single, bound in [(False, 1e-8), (True, 1e-5)]:
                for flags, failures in controls:
                    with self.subTest(fixture=fixture, single=single, fault=flags):
                        actual = candidate_trace(tokens, single=single, **flags)
                        report = compare(expected, actual, bound, bound, 2, 1.0,
                                         activation_rtol=bound, logit_rtol=bound)
                        self.assertEqual(report["failures"], failures)
                        self.assertEqual(report["passed"], not failures)
                        if failures:
                            self.assertEqual(report["activations"][failures[0]]["first_outside_bound"][0], 0)


def write_synthetic_gguf(path, synthetic):
    """Encode a two-layer development fixture with independent hand-packed rows."""
    def string(text):
        data = text.encode()
        return struct.pack("<Q", len(data)) + data

    fields = {
        "general.architecture": (8, string("qwen3")),
        "tokenizer.ggml.tokens": (9, struct.pack("<IQ", 8, synthetic.VOCAB)
                                  + b"".join(string(str(token)) for token in range(synthetic.VOCAB))),
        "qwen3.attention.layer_norm_rms_epsilon": (6, struct.pack("<f", 1e-6)),
        "qwen3.rope.freq_base": (6, struct.pack("<f", 16.0)),
    }
    for key, value in [
        ("block_count", 2), ("context_length", len(synthetic.TOKENS)),
        ("embedding_length", synthetic.HIDDEN), ("feed_forward_length", synthetic.MLP),
        ("attention.head_count", synthetic.QUERY_HEADS), ("attention.head_count_kv", synthetic.KV_HEADS),
        ("attention.key_length", synthetic.HEAD_DIM), ("attention.value_length", synthetic.HEAD_DIM),
    ]:
        fields[f"qwen3.{key}"] = (4, struct.pack("<I", value))

    tensors = {}

    def weight(name, shape, salt, mean=0.0):
        values = synthetic.parameter(shape, salt, mean).reshape(-1).tolist()
        if name == "output":
            values[0] += 1
        tensors[f"{name}.weight"] = shape[::-1], 0, struct.pack(f"<{len(values)}f", *values)

    hidden, vocab, mlp = synthetic.HIDDEN, synthetic.VOCAB, synthetic.MLP
    dim = synthetic.HEAD_DIM
    q_width, kv_width = synthetic.QUERY_HEADS * dim, synthetic.KV_HEADS * dim
    weight("token_embd", (vocab, hidden), 1)
    weight("output", (vocab, hidden), 1)
    weight("output_norm", (hidden,), 2, mean=1.0)
    for index, salt in enumerate((10, 30)):
        for name, shape, offset, mean in [
            ("attn_norm", (hidden,), 0, 1.0), ("attn_q", (q_width, hidden), 1, 0),
            ("attn_k", (kv_width, hidden), 2, 0), ("attn_v", (kv_width, hidden), 3, 0),
            ("attn_q_norm", (dim,), 4, 1.0), ("attn_k_norm", (dim,), 5, 1.0),
            ("attn_output", (hidden, q_width), 6, 0), ("ffn_norm", (hidden,), 7, 1.0),
            ("ffn_gate", (mlp, hidden), 8, 0), ("ffn_up", (mlp, hidden), 9, 0),
            ("ffn_down", (hidden, mlp), 10, 0),
        ]:
            weight(f"blk.{index}.{name}", shape, salt + offset, mean)

    q4_header = struct.pack("<ee", 1.0, 0.0) + bytes([1] * 4 + [0] * 4 + [1] * 4)
    q4 = b"".join(q4_header + bytes([quants]) * 128 for quants in (0x33, 0x77))
    tensors["synthetic.q4"] = (256, 2), 12, q4
    q6 = b"".join(bytes([quants]) * 128 + bytes([0xAA]) * 64 + bytes([1]) * 16
                  + struct.pack("<e", 1.0) for quants in (0x22, 0x77))
    tensors["synthetic.q6"] = (256, 2), 14, q6

    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(fields)))
    for name, (dtype, raw) in fields.items():
        header += string(name) + struct.pack("<I", dtype) + raw
    payload = bytearray()
    for name, (dims, dtype, raw) in tensors.items():
        header += string(name) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, dtype, len(payload))
        payload += raw
        payload += bytes(-len(payload) % 32)
    path.write_bytes(header + bytes(-len(header) % 32) + payload)


@unittest.skipUnless(os.getenv("TETANUS_GGML_TEST_LIB"), "set TETANUS_GGML_TEST_LIB for GGML/PyTorch integration")
class GgufOracleTests(unittest.TestCase):
    def test_synthetic_gguf_with_distinct_output_and_quantized_rows(self):
        import torch
        import oracle as synthetic

        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            fixture = Path(directory) / "synthetic.gguf"
            write_synthetic_gguf(fixture, synthetic)
            with fixture.open("rb") as model_file:
                model = Gguf(model_file, Path(os.environ["TETANUS_GGML_TEST_LIB"]), torch)
                for kind, first in [("q4", 3.0), ("q6", 2.0)]:
                    self.assertEqual(model.read_rows(f"synthetic.{kind}", 0, 2, (2, 256)).tolist(),
                                     [[first] * 256, [7.0] * 256])
                    self.assertEqual(model.read_rows(f"synthetic.{kind}", 1, 1, (2, 256)).tolist(),
                                     [[7.0] * 256])
                result = forward(torch, model, synthetic.TOKENS, {0, 1})

        actual = torch.tensor(result["logits"], dtype=torch.float64)
        output_delta = torch.tensor(result["activations"]["final_norm"], dtype=torch.float64)[:, 0]
        self.assertGreater(output_delta.abs().max().item(), 0.1)
        actual[:, 0] -= output_delta
        torch.testing.assert_close(actual, synthetic.oracle(), atol=3e-6, rtol=0)
        self.assertEqual(len(result["activations"]), 13)
        self.assertEqual(len(result["activations"]["001.q_rope"][0]), synthetic.QUERY_HEADS * synthetic.HEAD_DIM)


if __name__ == "__main__":
    unittest.main()
