"""Synthetic model files and tokenizer receipts. No weights or backend."""
from dataclasses import asdict, replace
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.matched import Arm, Checkpoint, Request
from preflight import check


class FakeRuntime:
    template_bytes = b"synthetic fixed template"
    context_size = 512
    markers = {
        "<|im_start|>": 151644, "<|im_end|>": 151645, "<think>": 151667, "</think>": 151668,
    }

    def __init__(self):
        self.calls = []

    def tokenize(self, text, *, add_special, parse_special):
        self.calls.append((text, add_special, parse_special))
        ids = []
        while text:
            for marker, token in self.markers.items():
                if parse_special and text.startswith(marker):
                    ids.append(token)
                    text = text[len(marker):]
                    break
            else:
                ids.append(ord(text[0]))
                text = text[1:]
        return tuple(ids)

    def detokenize(self, ids):
        markers = {value: key for key, value in self.markers.items()}
        return "".join(markers.get(token, chr(token)) for token in ids)

    def is_eog(self, token):
        return token == 151645


class PreflightTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.runtime = FakeRuntime()
        self.manifest = self.root / "manifest"
        template_sha = hashlib.sha256(self.runtime.template_bytes).hexdigest()
        pins = {checkpoint: (*fields[:3], template_sha)
                for checkpoint, fields in check.TEMPLATES.items()}
        self.addCleanup(patch.stopall)
        patch.object(check, "MANIFEST", self.manifest).start()
        patch.object(check, "TEMPLATES", pins).start()
        self.paths = {}
        rows = []
        for checkpoint, (key, name, revision, _) in pins.items():
            payload = ("fake " + name).encode()
            path = self.root / (key + ".gguf")
            path.write_bytes(payload)
            self.paths[checkpoint] = path
            rows.append(f"{key} unsloth/{name}-GGUF {revision} {name}-Q4_K_M.gguf "
                        f"{len(payload)} {hashlib.sha256(payload).hexdigest()}\n")
        self.manifest.write_text("".join(rows))

    def request(self, checkpoint=Checkpoint.THINKING_2507):
        thinking = checkpoint is Checkpoint.THINKING_2507
        arm = Arm("test", checkpoint, check.artifact_identity(checkpoint), "Q4_K_M",
                  30 if thinking else 0, closure_policy=check.CLOSURE_POLICY if thinking else None)
        return Request(arm, "A public prompt\nCafé?", ("YES", "Y", "NO"), 4, 512, 1)

    def prepare(self, request):
        with check.verify_checkpoint(request.arm.checkpoint, self.root) as verified:
            return check.prepare_request(verified, request, self.runtime)

    def test_both_fixed_templates_and_prefix_choices(self):
        for checkpoint in self.paths:
            with self.subTest(checkpoint=checkpoint):
                request = self.request(checkpoint)
                prepared = self.prepare(request)
                thinking = checkpoint is Checkpoint.THINKING_2507
                expected = "<|im_start|>user\nA public prompt\nCafé?<|im_end|>\n<|im_start|>assistant\n"
                if thinking:
                    expected += "<think>\n"
                self.assertEqual(self.runtime.detokenize(prepared.prompt_tokens), expected)
                self.assertEqual(prepared.thought_end, 151668 if thinking else None)
                self.assertEqual(prepared.forced_closure, (151668,) if thinking else ())
                self.assertEqual(prepared.answer_end, 151645)
                self.assertEqual(prepared.label_tokens, {"YES": (89, 69, 83), "Y": (89,), "NO": (78, 79)})
                self.assertIn(("YES", False, False), self.runtime.calls)
                self.assertIn((expected, False, True), self.runtime.calls)
                self.assertEqual(prepared.required_context,
                                 len(prepared.prompt_tokens) + 4 + (31 if thinking else 0))
                json.dumps(asdict(prepared))

    def test_public_choice_groups_fit_the_fake_runtime(self):
        choice_file = Path(__file__).resolve().parents[1] / "recall/choices.tsv"
        groups = {"deduction": ["YES", "NO", "BOTH", "UNKNOWN"]}
        for line in choice_file.read_text().splitlines()[1:]:
            capability, label = line.split("\t")
            groups.setdefault(capability, []).append(label)
        for checkpoint in self.paths:
            for capability, choices in groups.items():
                with self.subTest(checkpoint=checkpoint, capability=capability):
                    request = replace(self.request(checkpoint), choices=tuple(choices), final_limit=16)
                    self.assertEqual(list(self.prepare(request).label_tokens), choices)

    def test_local_aliases_are_from_locked_keys(self):
        for checkpoint, alias in (
            (Checkpoint.INSTRUCT_2507, "qwen3-4b.gguf"),
            (Checkpoint.THINKING_2507, "qwen3-4b-thinking-2507.gguf"),
        ):
            with self.subTest(checkpoint=checkpoint):
                with check.verify_checkpoint(checkpoint, self.root) as verified:
                    self.assertEqual(verified.model_file.read(), (self.root / alias).read_bytes())

    def test_open_rewound_stream_and_length_and_digest_rejected(self):
        checkpoint = Checkpoint.THINKING_2507
        path = self.paths[checkpoint]
        payload = path.read_bytes()
        with check.verify_checkpoint(checkpoint, self.root) as verified:
            self.assertEqual(verified.model_file.read(), payload)
        self.assertTrue(verified.model_file.closed)
        for contents, message in ((payload[:-1], "byte length"), (b"x" * len(payload), "SHA-256")):
            path.write_bytes(contents)
            with self.assertRaisesRegex(ValueError, message):
                self.prepare(self.request())

    def test_uncached_verification_restores_same_rewound_descriptor(self):
        checkpoint = Checkpoint.THINKING_2507
        with patch.object(check.sys, "platform", "darwin"), patch.object(
            check.fcntl, "fcntl", return_value=0,
        ) as toggle:
            with check.verify_checkpoint(checkpoint, self.root, uncached=True) as verified:
                enable, restore = [call.args for call in toggle.call_args_list]
                self.assertEqual(enable, (verified.model_file.fileno(), 48, 1))
                self.assertEqual(restore, (*enable[:2], 0))
                self.assertEqual(verified.model_file.tell(), 0)
                self.assertEqual(verified.model_file.read(), self.paths[checkpoint].read_bytes())

    def test_uncached_hash_failure_still_restores_cache(self):
        checkpoint = Checkpoint.THINKING_2507
        with patch.object(check.sys, "platform", "darwin"), patch.object(
            check.fcntl, "fcntl", return_value=0,
        ) as toggle, patch.object(check.hashlib, "sha256") as digest:
            def fail_during_hash(_block):
                self.assertEqual([call.args[-1] for call in toggle.call_args_list], [1])
                raise OSError("synthetic hash failure")

            digest.return_value.update.side_effect = fail_during_hash
            with self.assertRaisesRegex(OSError, "synthetic hash failure"):
                with check.verify_checkpoint(checkpoint, self.root, uncached=True):
                    self.fail("failed verification yielded a stream")
            self.assertEqual([call.args[-1] for call in toggle.call_args_list], [1, 0])

    def test_uncached_toggle_errors_fail_closed(self):
        checkpoint = Checkpoint.THINKING_2507
        for outcomes, message in (
            ([1], "disable"),
            ([OSError("enable error")], "enable error"),
            ([0, 1], "restore"),
            ([0, OSError("restore error")], "restore error"),
        ):
            with self.subTest(outcomes=outcomes), patch.object(
                check.sys, "platform", "darwin",
            ), patch.object(check.fcntl, "fcntl", side_effect=outcomes):
                with self.assertRaisesRegex(OSError, message):
                    with check.verify_checkpoint(checkpoint, self.root, uncached=True):
                        self.fail("cache toggle failure yielded a stream")

    def test_cached_default_and_unsupported_uncached_mode_do_not_toggle(self):
        checkpoint = Checkpoint.THINKING_2507
        with patch.object(check.sys, "platform", "linux"), patch.object(
            check.fcntl, "fcntl",
        ) as toggle:
            with check.verify_checkpoint(checkpoint, self.root):
                pass
            with self.assertRaisesRegex(RuntimeError, "requires Darwin"):
                with check.verify_checkpoint(checkpoint, self.root, uncached=True):
                    self.fail("unsupported mode yielded a stream")
            toggle.assert_not_called()

    def test_locked_path_cannot_be_symlink(self):
        checkpoint = Checkpoint.THINKING_2507
        path = self.paths[checkpoint]
        sibling = path.with_suffix(".saved")
        path.rename(sibling)
        path.symlink_to(sibling)
        with self.assertRaises(OSError):
            self.prepare(self.request())

    def test_duplicate_and_wrong_source_pins_fail_closed(self):
        rows = self.manifest.read_text()
        for contents in (rows + rows, rows.replace("unsloth/", "other/")):
            self.manifest.write_text(contents)
            with self.assertRaises(ValueError):
                self.request()

    def test_reject_wrong_template_before_tokenizer(self):
        self.runtime.template_bytes += b"\n"
        with self.assertRaisesRegex(ValueError, "template differs"):
            self.prepare(self.request())
        self.assertEqual(self.runtime.calls, [])

    def test_reject_reserved_prompt_markers_and_eog_fault(self):
        request = self.request()
        bad = replace(request, prompt=request.prompt + "</think>")
        with self.assertRaisesRegex(ValueError, "template syntax"):
            self.prepare(bad)
        self.runtime.is_eog = lambda token: token in (151645, 151668)
        with self.assertRaisesRegex(ValueError, "termination semantics"):
            self.prepare(request)

    def test_reject_wrong_thought_end_id_and_render_corruption(self):
        request = self.request()
        self.runtime.markers = {**FakeRuntime.markers, "</think>": 1000}
        with self.assertRaisesRegex(ValueError, "boundary token"):
            self.prepare(request)
        self.runtime.markers = FakeRuntime.markers
        tokenize = self.runtime.tokenize

        def corrupt(text, **kwargs):
            ids = tokenize(text, **kwargs)
            return (151645, *ids) if text.startswith("<|im_start|>user") else ids

        self.runtime.tokenize = corrupt
        with self.assertRaisesRegex(ValueError, "round-trip"):
            self.prepare(request)

    def test_final_includes_terminator_and_context_includes_full_reserve(self):
        request = self.request()
        required = self.prepare(request).required_context
        self.assertEqual(self.prepare(replace(request, context_limit=required)).required_context,
                         required)
        for bad, message in (
            (replace(request, context_limit=required - 1), "reserved generation"),
            (replace(request, context_limit=513), "supported context"),
            (replace(request, final_limit=3), "exact token grammar"),
            (replace(request, choices=("YES", "YES")), "duplicate"),
            (replace(request, choices=("YES", "</think>")), "invalid"),
            (replace(request, arm=replace(request.arm, artifact_id="different")), "arm does not match"),
            (replace(request, arm=replace(request.arm, closure_policy="different")), "closure policy"),
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, message):
                self.prepare(bad)


if __name__ == "__main__":
    unittest.main()
