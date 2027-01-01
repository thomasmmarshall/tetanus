"""Synthetic channel and roster checks. No checkpoint, compiler or backend access."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from harness.matched import Arm, Checkpoint, Request
from inventory import collect, summarize, tokenize_worker
from plan import ARM_SPECS


class InventoryTest(unittest.TestCase):
    def test_worker_uses_verified_vocabulary_only(self):
        pipe = Mock()
        request, prepared, proof = object(), object(), object()
        pipe.recv.side_effect = [request, None]
        checkpoint = Checkpoint.INSTRUCT_2507
        verified = SimpleNamespace(artifact_id="test")
        vocabulary = object()
        with patch("inventory.verify_checkpoint") as verify, patch(
            "live.native.open_vocabulary", create=True,
        ) as open_vocab, patch("inventory.prepare_request", return_value=prepared) as prepare, patch(
            "inventory.validate_prepared",
        ) as validate, patch("inventory.fingerprint", return_value=proof) as fingerprint:
            verify.return_value.__enter__.return_value = verified
            open_vocab.return_value.__enter__.return_value = vocabulary
            tokenize_worker(pipe, "models", "shim", checkpoint, "runtime")
            verify.assert_called_once_with(checkpoint, "models", uncached=True)
            open_vocab.assert_called_once_with("shim", verified, "runtime")
            prepare.assert_called_once_with(verified, request, vocabulary)
            validate.assert_called_once_with(request, prepared, vocabulary)
            fingerprint.assert_called_once_with(prepared)
        self.assertEqual(pipe.send.call_args_list, [
            call(("ready", "test")), call(("token", proof)), call(("closed",)),
        ])
        pipe.close.assert_called_once_with()

    def test_longest_budget_and_exact_fit(self):
        arm = Arm("thinking-512", Checkpoint.THINKING_2507, "test", "Q4_K_M", 512)
        cases = [SimpleNamespace(id="fit"), SimpleNamespace(id="oversize")]
        requests = [Request(arm, c.id, ("YES", "NO"), 16, 2048, i)
                    for i, c in enumerate(cases)]
        plan = SimpleNamespace(cases=cases, request=lambda _arm, i: requests[i])
        session = Mock()
        session.process.exitcode = 0
        proofs = [dict(prompt_tokens=n, required=n + 529, closure=[151668],
                       thought_end=151668, end=151645, sha256="a" * 64,
                       final_lengths={"YES": 2, "NO": 2}) for n in (495, 1008)]
        session.receive.side_effect = [("test",), *((proof,) for proof in proofs), ()]
        monitor = Mock()
        rows = collect(session, monitor, "fixture", plan, [(arm, 0), (arm, 1)], float("inf"))
        self.assertEqual([row["required"] for row in rows], [1024, 1537])
        self.assertEqual([row["fits"] for row in rows], [
            {"1024": True, "1536": True}, {"1024": False, "1536": False},
        ])
        self.assertEqual([c.args[0] for c in session.pipe.send.call_args_list], [*requests, None])
        monitor.read.assert_called_once_with("fixture", "vocabulary_open")

    def test_bad_checkpoint_stops_before_requests(self):
        session = Mock()
        session.receive.return_value = ("wrong",)
        arm = SimpleNamespace(artifact_id="right")
        with self.assertRaisesRegex(ValueError, "wrong inventory checkpoint"):
            collect(session, Mock(), "fixture", None, [(arm, 0)], float("inf"))
        session.pipe.send.assert_not_called()

    def test_invalid_proof_stops_before_next_request(self):
        arm = Arm("instruct", Checkpoint.INSTRUCT_2507, "test", "Q4_K_M", 0)
        request = Request(arm, "prompt", ("YES", "NO"), 16, 2048, 0)
        plan = SimpleNamespace(request=lambda *_: request)
        proof = dict(prompt_tokens=4, required=4, closure=[], thought_end=None,
                     end=151645, sha256="a" * 64, final_lengths={"YES": 2, "NO": 2})
        session = Mock()
        session.receive.side_effect = [("test",), (proof,)]
        with self.assertRaisesRegex(ValueError, "invalid token attestation"):
            collect(session, Mock(), "fixture", plan, [(arm, 0), (arm, 1)], float("inf"))
        self.assertEqual(session.pipe.send.call_count, 1)

    def test_summary_requires_every_exact_cell_once(self):
        rows = [dict(cell=f"{arm}/{index}", arm=arm, prompt_tokens=1008 if index else 495,
                     required=1537 if index else 1024,
                     fits={"1024": not index, "1536": not index})
                for arm, _, _ in ARM_SPECS for index in range(108)]
        expected = {row["cell"] for row in rows}
        summary = summarize(rows, expected)
        self.assertEqual(summary["thinking-512"], dict(cells=108, max_prompt=1008,
                         max_required=1537, over={"1024": 107, "1536": 107}))
        for broken in (rows[:-1], rows[:-1] + rows[:1]):
            with self.assertRaises(ValueError):
                summarize(broken, expected)


if __name__ == "__main__":
    unittest.main()
