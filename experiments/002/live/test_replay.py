"""Replay independent native control vectors through the study's Python policy."""
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, main

from harness.matched import Arm, Checkpoint, Request
from live.adapter import LiveAdapter
from preflight.check import prepare_request


DATA = json.loads(Path(__file__).with_name("replay.json").read_text())
TEXT = {v: k for k, v in DATA["pieces"].items()}


def choose(overrides, allowed):
    scores = [-10.] * 151936
    for key, value in overrides.items():
        scores[int(key)] = value
    ids = (sorted(allowed) if allowed is not None else
           [i for i in range(len(scores)) if i not in DATA["eog"]])
    if not all(isfinite(scores[i]) for i in ids):
        raise ValueError("nonfinite eligible score")
    return max(ids, key=scores.__getitem__)


class Replay:
    template_bytes = b"synthetic"

    def __init__(self, test, case, split, request):
        self.test = test
        self.prompt = DATA["prompts"][case["mode"]]
        self.expected = self.prompt + case["tail"]
        self.rows = iter(case["rows"])
        self.position = 0
        self.split = split
        self.context_size = request.context_limit
        self.verified = SimpleNamespace(
            model_file=SimpleNamespace(closed=False), checkpoint=request.arm.checkpoint,
            artifact_id="fixture", template_sha256=sha256(self.template_bytes).hexdigest())

    def tokenize(self, text, *, add_special, parse_special):
        self.test.assertFalse(add_special)
        self.test.assertEqual(parse_special, text not in DATA["labels"])
        while text:
            piece = next(p for p in DATA["pieces"] if text.startswith(p))
            yield DATA["pieces"][piece]
            text = text[len(piece):]

    def detokenize(self, tokens):
        return "".join(TEXT[i] for i in tokens)

    def is_eog(self, token):
        return token in DATA["eog"]

    @contextmanager
    def open_context(self, limit, seed):
        yield self
        self.test.assertEqual(self.position, len(self.expected))
        self.test.assertIsNone(next(self.rows, None))

    def append(self, tokens):
        chunks = [tokens]
        if not self.position:
            self.test.assertEqual(list(tokens), self.prompt)
            if self.split:
                chunks = [tokens[:4], tokens[4:]]
        else:
            self.test.assertEqual(len(tokens), 1)
        for chunk in chunks:
            end = self.position + len(chunk)
            self.test.assertEqual(list(chunk), self.expected[self.position:end])
            self.position = end

    def greedy(self, allowed=None):
        position, mask, scores, winner = next(self.rows)
        self.test.assertEqual(self.position - 1, position)
        self.test.assertEqual(None if allowed is None else list(allowed), mask)
        selected = choose(scores, allowed)
        self.test.assertEqual(selected, winner)
        return selected


class NativeControls(TestCase):
    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            choose({"8": float("-inf")}, [5, 8])
        self.assertEqual(choose({"9": float("nan")}, [8, 5]), 5)

    def test_replay(self):
        self.assertEqual(len(DATA["cases"]), 4)
        for case in DATA["cases"]:
            for split in (False, True):
                with self.subTest(case=case["name"], split=split):
                    self.replay(case, split)

    def replay(self, case, split):
        thinking = case["mode"] == "thinking"
        checkpoint = Checkpoint.THINKING_2507 if thinking else Checkpoint.INSTRUCT_2507
        arm = Arm(case["mode"], checkpoint, "fixture", "Q4_K_M", 2 if thinking else 0,
                  closure_policy="qwen3-2507:end-think-only" if thinking else None)
        request = Request(arm, "Q", tuple(DATA["labels"]), 3, 17 if thinking else 12, 42)
        session = Replay(self, case, split, request)
        plan = prepare_request(session.verified, request, session)
        self.assertEqual(plan.label_tokens, {k: tuple(v) for k, v in DATA["labels"].items()})
        adapter = LiveAdapter(session, lambda *_: plan)
        r = adapter(replace(request, final_limit=case.get("final_limit", 3)))
        self.assertEqual([r.reasoning_tokens, r.boundary_tokens, r.final_tokens,
                          r.reasoning_stop.value, r.final_stop.value, r.answer], case["result"])


if __name__ == "__main__":
    main()
