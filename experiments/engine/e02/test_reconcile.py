from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from reconcile import compare, main, validate_pinned
from gguf_oracle import TensorRows


REPORT = """model	qwen3-1.7b
file_bytes	704
header_and_directory_bytes	119
header_alignment_bytes	9
tensor_payload_bytes	576
inter_tensor_and_leading_data_gap_bytes	0
trailing_bytes	0
kv_state_elements_per_cached_token	8

logical_tensor	stored_tensor	component	access	shape_ggml_order	dtype	block_elements	block_bytes	scale_bytes_per_block	row_bytes	file_offset_bytes	source_payload_bytes	logical_bytes_no_logits	logical_bytes_with_logits
token_embd.weight	token_embd.weight	embeddings	selected_row	256x4	Q4_K	256	144	16	144	128	576	144	144
output.weight	token_embd.weight	output	logits_only	256x4	Q4_K	256	144	16	144	128	576	0	576

component	logical_bytes_no_logits	logical_bytes_with_logits
embeddings	144	144
output	0	576
total	144	720
"""


class ReconcileTest(unittest.TestCase):
    def test_accepts_exact_rows_and_rejects_planted_mismatches(self):
        directory = {"token_embd.weight": TensorRows(128, 144, (4, 256), 12)}
        self.assertEqual(compare(REPORT, directory, 128, 704, 8)["physical_tensors"], 1)
        for old, new in [
            ("\t128\t576", "\t129\t576"),
            ("256x4", "4x256"),
            ("header_alignment_bytes\t9", "header_alignment_bytes\t8"),
            ("total\t144\t720", "total\t144\t719"),
        ]:
            with self.subTest(field=old), self.assertRaises(ValueError):
                compare(REPORT.replace(old, new), directory, 128, 704, 8)


    def test_pinned_postconditions_reject_matching_but_wrong_inventories(self):
        expected = {"physical_tensors": 311, "payload_bytes": 1_276_487_680}
        directory = {"output.weight": TensorRows(128, 144, (4, 256), 12)}
        self.assertEqual(validate_pinned(expected, directory)["output_source"], "output.weight")
        for key in expected:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                validate_pinned({**expected, key: expected[key] - 1}, directory)
        tied = {"token_embd.weight": directory["output.weight"]}
        with self.assertRaisesRegex(ValueError, r"explicit output\.weight"):
            validate_pinned(expected, tied)


    def test_entry_point_opens_installed_name_and_checks_manifest(self):
        with TemporaryDirectory() as temporary:
            models = Path(temporary)
            payload = bytes(704)
            (models / "qwen3-1.7b.gguf").write_bytes(payload)
            manifest = models / "manifest"
            manifest.write_text(
                f"qwen3-1.7b repo revision Upstream-Name.gguf {len(payload)} "
                f"{sha256(payload).hexdigest()}\n"
            )
            output = StringIO()
            args = ["reconcile.py", "--models", str(models), "--binary", "fake-binary",
                    "--ggml", "fake-library"]
            oracle = SimpleNamespace(
                tensors={"token_embd.weight": TensorRows(128, 144, (4, 256), 12)},
                data_offset=128,
                config={"layers": 1, "kv_heads": 1, "head_dim": 4},
            )
            with patch.object(sys, "argv", args), patch("gguf_oracle.MANIFEST", manifest), \
                    patch("reconcile.Gguf", return_value=oracle) as read_directory, \
                    patch("reconcile.subprocess.check_output", return_value=REPORT) as inspect, \
                    patch("reconcile.validate_pinned", side_effect=lambda result, _: result), \
                    redirect_stdout(output):
                main()
                self.assertEqual(Path(read_directory.call_args.args[0].name).name,
                                 "qwen3-1.7b.gguf")
                self.assertEqual(inspect.call_args.kwargs["env"]["TETANUS_MODELS_DIR"],
                                 str(models.resolve()))
                self.assertEqual(json.loads(output.getvalue())["model"]["filename"],
                                 "Upstream-Name.gguf")
                (models / "qwen3-1.7b.gguf").write_bytes(bytes([1]) * len(payload))
                read_directory.reset_mock()
                inspect.reset_mock()
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    main()
                read_directory.assert_not_called()
                inspect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
