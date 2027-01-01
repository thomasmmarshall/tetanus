"""Exercise exact native-generation policy with small scripted token fixtures."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch

from harness.matched import (
    Arm, Case, Checkpoint, FinalStop, ReasoningStop, Request, Settings,
    _validate_receipt, run_matched,
)
from live.adapter import LiveAdapter, validate_prepared
from live.native import RuntimeSettings, _Session, open_vocabulary


INSTRUCT = Arm("instruct", Checkpoint.INSTRUCT_2507, "fake-instruct", "Q4_K_M", 0)
THINKING = Arm("thinking", Checkpoint.THINKING_2507, "fake-thinking", "Q4_K_M", 2,
               closure_policy="qwen3-2507:end-think-only")
LABELS = {"A": (5,), "AB": (5, 7), "C": (8,)}
CHOOSE = tuple(LABELS)
THOUGHT, END, ALTERNATE_END = 1, 2, 3


@dataclass(frozen=True)
class Prepared:
    prompt_tokens: tuple = (42, 43)
    label_tokens: dict = None
    answer_end: int = END
    thought_end: int = None
    forced_closure: tuple = ()


def prepared(thinks=False):
    return Prepared(label_tokens=LABELS, thought_end=THOUGHT if thinks else None,
                    forced_closure=(THOUGHT,) if thinks else ())


class Fake:
    verified = object()

    def __init__(self, script):
        self.script = iter(script)
        self.events = []

    @contextmanager
    def open_context(self, limit, seed):
        self.events.append(("open", limit, seed))
        try:
            yield self
        finally:
            self.events.append(("close",))

    def append(self, tokens):
        self.events.append(("append", tokens))

    def greedy(self, allowed=None):
        self.events.append(("sample", allowed))
        return next(self.script)

    @staticmethod
    def is_eog(token):
        return token in (END, ALTERNATE_END)

    @staticmethod
    def detokenize(tokens):
        return {ids: label for label, ids in LABELS.items()}[tokens]


class AdapterTest(TestCase):
    def run_script(self, script, *, arm=INSTRUCT, context=12, final=4, plan=None):
        request = Request(arm, "public fixture", CHOOSE, final, context, 42)
        session = Fake(script)
        now = iter((100, 145))
        backend = LiveAdapter(session, lambda *_: plan or prepared(arm.thinks),
                              clock=lambda: next(now))
        receipt = backend(request)
        _validate_receipt(request, receipt)
        self.assertEqual(receipt.elapsed_ns, 45)
        self.assertEqual(session.events[0], ("open", context, 42))
        self.assertEqual(session.events[-1], ("close",))
        return receipt, session.events[1:-1]

    def test_prefix_label_can_extend_or_end_and_eog_is_counted(self):
        receipt, events = self.run_script([5, 7, END])
        self.assertEqual((receipt.answer, receipt.final_tokens, receipt.total_tokens), ("AB", 3, 5))
        self.assertEqual(events, [
            ("append", (42, 43)), ("sample", (5, 8)), ("append", (5,)),
            ("sample", (END, 7)), ("append", (7,)), ("sample", (END,)),
        ])
        receipt, _ = self.run_script([5, END])
        self.assertEqual(receipt.answer, "A")

    def test_context_runs_through_natural_and_capped_boundary(self):
        for reasoning, script, stop in [
            ((9,), [9, THOUGHT, 8, END], ReasoningStop.NATURAL),
            ((9, 10), [9, 10, 8, END], ReasoningStop.CAPPED),
            ((), [THOUGHT, 8, END], ReasoningStop.NATURAL),
        ]:
            with self.subTest(stop=stop, reasoning=reasoning):
                receipt, events = self.run_script(script, arm=THINKING)
                self.assertEqual((receipt.reasoning_stop, receipt.final_stop),
                                 (stop, FinalStop.COMPLETE))
                self.assertEqual((receipt.reasoning_tokens, receipt.boundary_tokens,
                                  receipt.final_tokens, receipt.answer), (len(reasoning), 1, 2, "C"))
                self.assertEqual(events, [
                    ("append", (42, 43)),
                    *[event for token in reasoning for event in
                      [("sample", None), ("append", (token,))]],
                    *([("sample", None)] if stop is ReasoningStop.NATURAL else []),
                    ("append", (THOUGHT,)), ("sample", (5, 8)), ("append", (8,)),
                    ("sample", (END,)),
                ])

    def test_final_limit_does_not_score_unterminated_label(self):
        receipt, events = self.run_script([8], final=1)
        self.assertEqual((receipt.final_stop, receipt.final_tokens, receipt.answer),
                         (FinalStop.FINAL_LIMIT, 1, None))
        self.assertEqual(events, [("append", (42, 43)), ("sample", (5, 8))])

    def test_exact_eog_at_both_caps_is_complete(self):
        receipt, _ = self.run_script([8, END], context=4, final=2)
        self.assertEqual((receipt.final_stop, receipt.answer, receipt.total_tokens),
                         (FinalStop.COMPLETE, "C", 4))

    def test_context_exhaustion_before_reasoning_cap_and_at_forced_closure(self):
        receipt, _ = self.run_script([9], arm=THINKING, context=3)
        self.assertEqual((receipt.reasoning_stop, receipt.final_stop, receipt.reasoning_tokens),
                         (ReasoningStop.INTERRUPTED, FinalStop.CONTEXT_LIMIT, 1))
        receipt, _ = self.run_script([9, 10], arm=THINKING, context=4)
        self.assertEqual((receipt.reasoning_stop, receipt.boundary_tokens,
                          receipt.required_boundary_tokens, receipt.total_tokens),
                         (ReasoningStop.CLOSURE_INTERRUPTED, 0, 1, 4))
        receipt, events = self.run_script([9, 10], arm=THINKING, context=5)
        self.assertEqual((receipt.reasoning_stop, receipt.final_stop, receipt.final_tokens),
                         (ReasoningStop.CAPPED, FinalStop.CONTEXT_LIMIT, 0))
        self.assertEqual(events[-1], ("append", (THOUGHT,)))

    def test_preflight_rejects_bad_tokens_before_opening_context(self):
        request = Request(THINKING, "public fixture", CHOOSE, 4, 12, 42)
        runtime = Fake(())
        plan = prepared(True)
        for invalid in (
            replace(plan, label_tokens={"A": (5,)}),
            replace(plan, label_tokens={**LABELS, "A": (END,)}),
            replace(plan, label_tokens={**LABELS, "A": (THOUGHT,)}),
            replace(plan, label_tokens={**LABELS, "A": (8,)}),
            replace(plan, answer_end=THOUGHT),
            replace(plan, thought_end=END),
            replace(plan, forced_closure=(9, THOUGHT)),
            replace(plan, prompt_tokens=()),
            replace(plan, prompt_tokens=(42,) * 13),
        ):
            with self.assertRaises(ValueError):
                validate_prepared(request, invalid, runtime)
        self.assertEqual(runtime.events, [])

    def test_unexpected_runtime_choices_abort_and_close(self):
        for arm, script in ((INSTRUCT, (END,)), (THINKING, (ALTERNATE_END,))):
            request = Request(arm, "fixture", CHOOSE, 4, 12, 42)
            runtime = Fake(script)
            with self.assertRaisesRegex(RuntimeError, "runtime"):
                LiveAdapter(runtime, lambda *_: prepared(arm.thinks))(request)
            self.assertEqual(runtime.events[-1], ("close",))

    def test_harness_keys_do_not_enter_generation_and_cells_start_fresh(self):
        runtime = Fake([5, END, THOUGHT, 8, END])
        requests = []

        def prepare(_, request, session):
            self.assertIs(session, runtime)
            self.assertFalse(hasattr(request, "expected"))
            requests.append(request)
            return prepared(request.arm.thinks)

        rows = run_matched(
            [Case("test", "fixture", "public prompt", CHOOSE, "C")],
            [INSTRUCT, THINKING], Settings(frozenset({"fixture"}), 4, 12, 100),
            LiveAdapter(runtime, prepare),
        )
        self.assertEqual([row.correct for row in rows], [False, True])
        self.assertEqual([request.seed for request in requests], [100, 100])
        self.assertEqual(runtime.events.count(("open", 12, 100)), 2)
        self.assertEqual(runtime.events.count(("close",)), 2)

    def test_native_session_validates_capacity_and_releases_failed_context(self):
        library = Mock()
        library.study_template.return_value = b"synthetic checkpoint template"
        library.study_context_train.return_value = 2048
        library.study_context_open_batched.side_effect = (11, 12)
        library.study_context_capacity.side_effect = (2048, 2304)
        model = SimpleNamespace(template_sha256=sha256(library.study_template.return_value).hexdigest())
        session = _Session(library, 1, model, RuntimeSettings())
        self.assertEqual(session.validate_context_capacity(), 2048)
        library.study_context_open_batched.assert_called_once_with(1, 2048, 512, 512, 4, True)
        with self.assertRaisesRegex(RuntimeError, "capacity drift"):
            session.validate_context_capacity()
        self.assertEqual([call.args for call in library.study_context_free.call_args_list],
                         [(11,), (12,)])
        self.assertIsNone(library.study_append.call_args)
        self.assertEqual(session.effective_settings["allocated_context_capacity"], 2048)
        with self.assertRaisesRegex(RuntimeError, "template"):
            _Session(library, 1, SimpleNamespace(template_sha256="bad"), RuntimeSettings())

    def test_vocabulary_uses_verified_descriptor_without_backend_or_context(self):
        library = Mock()
        library.study_template.return_value = b"synthetic checkpoint template"
        library.study_vocabulary_open.return_value = 9
        library.study_vocabulary_context_train.return_value = 2048
        library.study_is_eog.return_value = 1
        stream = Mock()
        stream.fileno.return_value = 42
        verified = SimpleNamespace(
            model_file=stream, template_sha256=sha256(library.study_template.return_value).hexdigest())
        with patch("live.native._bind", return_value=library):
            with open_vocabulary("fixture", verified, RuntimeSettings()) as vocabulary:
                self.assertFalse(hasattr(vocabulary, "open_context"))
                self.assertTrue(vocabulary.is_eog(END))
                self.assertEqual(vocabulary.context_size, 2048)
            stream.seek.assert_called_once_with(0)
            library.study_vocabulary_open.assert_called_once_with(42)
            library.study_vocabulary_free.assert_called_once_with(9)
            with self.assertRaisesRegex(RuntimeError, "closed"):
                vocabulary.is_eog(END)
            library.study_vocabulary_context_train.return_value = 1024
            with self.assertRaisesRegex(RuntimeError, "training context"):
                with open_vocabulary("fixture", verified, RuntimeSettings()):
                    self.fail("invalid training context was accepted")
            self.assertEqual(library.study_vocabulary_free.call_count, 2)
        for call in (library.study_backend_init, library.study_model_open,
                     library.study_context_open, library.study_append, library.study_backend_free):
            call.assert_not_called()

    def test_invalid_native_settings_fail_without_loading_library(self):
        for settings in ({"metal": 1}, {"context_limit": 1}, {"threads": 0}, {"batch": 2049}):
            with self.assertRaises(ValueError):
                RuntimeSettings(**settings)


if __name__ == "__main__":
    main()
