import unittest
from dataclasses import replace

from matched import (
    Arm, Case, Checkpoint, FinalStop, ReasoningStop, Receipt, RunAborted,
    Settings, run_matched, summarize,
)


INSTRUCT = Arm("instruct", Checkpoint.INSTRUCT_2507, "fixture-instruct", "Q4_K_M", 0)
THINKING = Arm(
    "thinking", Checkpoint.THINKING_2507, "fixture-thinking", "Q4_K_M", 8,
    closure_policy="fixture-boundary",
)
SETTINGS = Settings(frozenset({"binding", "deduction"}), 4, 32, 17)
CASES = (
    Case("a", "binding", "Is K mapped to 3?", ("YES", "NO"), "YES"),
    Case("b", "deduction", "Does J follow?", ("YES", "NO", "BOTH", "UNKNOWN"), "UNKNOWN"),
)
DIRECT = Receipt(10, 0, 0, 2, 100, ReasoningStop.DISABLED, FinalStop.COMPLETE, "YES")
THOUGHT = Receipt(11, 3, 1, 2, 200, ReasoningStop.NATURAL, FinalStop.COMPLETE, "YES")


def fixture(request):
    natural = THOUGHT if request.arm.thinks else DIRECT
    return replace(natural, answer=request.choices[0])


class MatchedTests(unittest.TestCase):
    def test_2507_templates_and_matched_controls(self):
        calls = []

        def backend(request):
            calls.append(request)
            return fixture(request)

        low = replace(THINKING, id="thinking-low", reasoning_limit=4)
        rows = run_matched(CASES, (INSTRUCT, THINKING, low), SETTINGS, backend)
        self.assertEqual([request.arm for request in calls], [INSTRUCT, THINKING, low] * 2)
        self.assertEqual([request.seed for request in calls], [17, 17, 17, 18, 18, 18])
        self.assertEqual([request.final_limit for request in calls], [4] * 6)
        self.assertEqual([request.context_limit for request in calls], [32] * 6)
        self.assertEqual([request.prompt for request in calls], [CASES[0].prompt] * 3 +
                         [CASES[1].prompt] * 3)
        self.assertEqual([request.choices for request in calls], [CASES[0].choices] * 3 +
                         [CASES[1].choices] * 3)
        self.assertTrue(all(not hasattr(request, "expected") for request in calls))
        self.assertEqual([row.correct for row in rows], [True] * 3 + [False] * 3)

    def test_hybrid_modes_are_explicit_and_matched(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                small = Arm("small", Checkpoint.HYBRID_1_7B, "fixture-small", "Q4_K_M",
                            8 if enabled else 0, enabled, "fixture-boundary" if enabled else None)
                large = replace(small, id="large", checkpoint=Checkpoint.HYBRID_8B,
                                artifact_id="fixture-large")
                rows = run_matched(CASES, (small, large), SETTINGS, fixture)
                self.assertEqual(len(rows), 4)
                self.assertEqual(
                    {row.receipt.reasoning_stop for row in rows},
                    {ReasoningStop.NATURAL if enabled else ReasoningStop.DISABLED},
                )
                with self.assertRaises(ValueError):
                    run_matched(CASES, (small, replace(large, enable_thinking=None)),
                                SETTINGS, fixture)

    def test_truncation_never_scores_partial_label(self):
        capped = replace(THOUGHT, reasoning_tokens=8, boundary_tokens=3,
                         reasoning_stop=ReasoningStop.CAPPED)
        at_final_limit = replace(capped, final_tokens=4, final_stop=FinalStop.FINAL_LIMIT)

        def backend(request):
            if not request.arm.thinks:
                return DIRECT
            return capped if request.seed == 17 else replace(at_final_limit, answer="UNKNOWN")

        rows = run_matched(CASES, (INSTRUCT, THINKING), SETTINGS, backend)
        self.assertTrue(rows[1].correct)
        self.assertFalse(rows[3].correct)
        counts = summarize(rows)
        self.assertEqual(counts["thinking", "binding"]["total_tokens"], 24)
        self.assertEqual(counts["thinking", "deduction"]["reasoning_capped"], 1)
        self.assertEqual(counts["thinking", "deduction"]["stop_final_limit"], 1)
        self.assertEqual(counts["thinking", "deduction"]["correct"], 0)

    def test_context_stop_in_reasoning_and_final_phase(self):
        for receipt in (
            replace(THOUGHT, reasoning_stop=ReasoningStop.INTERRUPTED, prompt_tokens=30,
                    reasoning_tokens=2, boundary_tokens=0, final_tokens=0,
                    final_stop=FinalStop.CONTEXT_LIMIT, answer=None),
            replace(THOUGHT, prompt_tokens=26, final_stop=FinalStop.CONTEXT_LIMIT),
        ):
            with self.subTest(receipt=receipt):
                rows = run_matched(CASES[:1], (INSTRUCT, THINKING), SETTINGS,
                                   lambda request: receipt if request.arm.thinks else DIRECT)
                self.assertFalse(rows[1].correct)
                self.assertEqual(rows[1].receipt.total_tokens, 32)

    def test_context_stop_during_forced_closure(self):
        interrupted = replace(
            THOUGHT, prompt_tokens=23, reasoning_tokens=8, boundary_tokens=0,
            final_tokens=0, reasoning_stop=ReasoningStop.CLOSURE_INTERRUPTED,
            final_stop=FinalStop.CONTEXT_LIMIT, answer=None, required_boundary_tokens=2,
        )
        for inserted in (0, 1):
            with self.subTest(inserted=inserted):
                rows = run_matched(
                    CASES[:1], (INSTRUCT, THINKING), SETTINGS,
                    lambda request: replace(interrupted, boundary_tokens=inserted)
                    if request.arm.thinks else DIRECT,
                )
                self.assertFalse(rows[1].correct)
                counts = summarize(rows)["thinking", "binding"]
                self.assertEqual(counts["total_tokens"], 31 + inserted)
                self.assertEqual(counts["reasoning_closure_interrupted"], 1)
                self.assertEqual(counts["stop_context_limit"], 1)

        for invalid in (
            replace(interrupted, required_boundary_tokens=None),
            replace(interrupted, required_boundary_tokens=1),
            replace(interrupted, boundary_tokens=2),
            replace(interrupted, reasoning_tokens=7),
            replace(interrupted, final_tokens=1),
            replace(interrupted, answer="YES"),
            replace(interrupted, final_stop=FinalStop.INVALID),
            replace(THOUGHT, required_boundary_tokens=2),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(RunAborted):
                run_matched(CASES[:1], (INSTRUCT, THINKING), SETTINGS,
                            lambda request: invalid if request.arm.thinks else DIRECT)

    def test_distinct_checkpoints_cannot_share_artifact(self):
        def backend(_):
            self.fail("artifact alias reached backend")

        alias = replace(THINKING, artifact_id=INSTRUCT.artifact_id)
        with self.assertRaisesRegex(ValueError, "distinct verified artifacts"):
            run_matched(CASES, (INSTRUCT, alias), SETTINGS, backend)

    def test_inconsistent_receipts_abort_without_retry(self):
        for bad in (
            replace(THOUGHT, reasoning_tokens=9),
            replace(THOUGHT, reasoning_tokens=8),
            replace(THOUGHT, final_tokens=5),
            replace(THOUGHT, prompt_tokens=28),
            replace(THOUGHT, boundary_tokens=0),
            replace(THOUGHT, elapsed_ns=-1),
            replace(THOUGHT, answer="YES\n"),
            replace(THOUGHT, final_stop=FinalStop.FINAL_LIMIT),
            replace(THOUGHT, final_stop=FinalStop.CONTEXT_LIMIT),
            replace(THOUGHT, reasoning_stop="natural"),
        ):
            with self.subTest(receipt=bad):
                calls = []

                def backend(request):
                    calls.append(request)
                    return bad if request.arm.thinks else DIRECT

                with self.assertRaises(RunAborted) as error:
                    run_matched(CASES, (INSTRUCT, THINKING), SETTINGS, backend)
                self.assertEqual(len(error.exception.completed), 1)
                self.assertEqual(len(calls), 2)
                self.assertIsInstance(error.exception.__cause__, ValueError)

    def test_backend_error_keeps_completed_rows(self):
        def backend(request):
            if request.arm.thinks:
                raise RuntimeError("fixture failure")
            return DIRECT

        with self.assertRaises(RunAborted) as error:
            run_matched(CASES, (INSTRUCT, THINKING), SETTINGS, backend)
        self.assertEqual([row.arm_id for row in error.exception.completed], [INSTRUCT.id])

    def test_invalid_plans_never_reach_backend(self):
        def backend(_):
            self.fail("invalid plan reached backend")

        for cases, arms, settings in (
            ((CASES[0], replace(CASES[1], family="sealed")), (INSTRUCT, THINKING), SETTINGS),
            ((CASES[0], CASES[0]), (INSTRUCT, THINKING), SETTINGS),
            (CASES, (INSTRUCT, replace(THINKING, enable_thinking=False)), SETTINGS),
            (CASES, (INSTRUCT, replace(THINKING, quantization="Q5_K_M")), SETTINGS),
            (CASES, (INSTRUCT, replace(THINKING, reasoning_limit=0)), SETTINGS),
            (CASES, (replace(INSTRUCT, reasoning_limit=1), THINKING), SETTINGS),
            (CASES, (INSTRUCT, THINKING), replace(SETTINGS, final_limit=32)),
            (CASES, (INSTRUCT, THINKING), replace(SETTINGS, seed=2**32 - 1)),
        ):
            with self.subTest(cases=cases, arms=arms, settings=settings):
                with self.assertRaises(ValueError):
                    run_matched(cases, arms, settings, backend)


if __name__ == "__main__":
    unittest.main()
