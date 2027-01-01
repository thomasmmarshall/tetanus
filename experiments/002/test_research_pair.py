"""Synthetic two-worker integration. No backend, inference or real host sampling."""
from pathlib import Path
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from harness.matched import Arm, Checkpoint
from plan import Plan, canonical, digest
import research_pair as p


def worker(pipe, models, library, artifact, controls, context, checkpoint, callback):
    if context != 768 or artifact != checkpoint.name or callback is not p.tokenize:
        raise ValueError("worker binding")
    for phase in p.diagnose.PHASES:
        pipe.send(("phase", phase, 10))
        if pipe.recv() != ("continue", phase):
            raise ValueError("bad acknowledgement")
        if phase == "freed":
            while (r := pipe.recv()) is not None:
                if r.context_limit != 768 or r.arm.checkpoint != checkpoint:
                    raise ValueError("wrong context or pin")
                thought = r.arm.reasoning_limit
                n = 203 if thought else 201
                pipe.send(("token", dict(
                    prompt_tokens=n, required=n + thought + int(bool(thought)) + 16,
                    closure=[151668] if thought else [], thought_end=151668 if thought else None,
                    end=151645, final_lengths={"A": 2, "B": 2}, sha256="a" * 64)))
    pipe.close()


def fixture():
    arms = tuple(Arm(name, cp, cp.name, "Q4_K_M", limit) for name, cp, limit in (
        ("instruct", Checkpoint.INSTRUCT_2507, 0),
        ("thinking-128", Checkpoint.THINKING_2507, 128),
        ("thinking-512", Checkpoint.THINKING_2507, 512)))
    cases = tuple(SimpleNamespace(id=str(i), prompt="Q", choices=("A", "B")) for i in range(108))
    settings = SimpleNamespace(final_limit=16, context_limit=2048, seed=20270101)
    return Plan(cases, arms, settings, {"settings": {}}, {})


class Pair(unittest.TestCase):
    def setUp(self):
        self.plan = fixture()
        self.events = []
        self.host = Mock(flagged=False, swap_bytes=0, terminal_error=None)
        self.expected = {}
        for size in (108, 324):
            keys = {f"{arm.id}/{i}": "a" * 64 for arm in self.plan.arms[:size // 108]
                    for i in range(108)}
            self.expected[size] = digest(canonical(keys).encode())

    def run_pair(self):
        with patch.object(p.diagnose, "probe", worker), patch.object(p, "EXPECTED", self.expected):
            p.execute(None, None, self.plan, self.host, time.monotonic() + 15, self.events.append)

    def test_all_cells_and_one_window(self):
        self.run_pair()
        self.host.start.assert_called_once()
        self.host.finish.assert_called_once()
        self.assertEqual(self.host.sample.call_count, 17)
        self.assertEqual(self.plan.settings.context_limit, 2048)
        self.assertEqual([e["event"] for e in self.events if e["event"] in ("checkpoint", "joined")],
                         ["checkpoint", "joined"] * 2)
        self.assertEqual([e["cells"] for e in self.events if e["event"] == "inventory"], [108, 324])
        self.assertEqual(self.events[-1]["event"], "research")

    def test_first_pin_drift_stops_second(self):
        self.expected[108] = "0" * 64
        with self.assertRaisesRegex(ValueError, "fingerprints"):
            self.run_pair()
        self.assertEqual(len(self.events[-1]["missing"]), 216)
        self.assertEqual(self.events[-1]["received"], 108)
        self.host.finish.assert_called_once()

    def test_between_worker_stop(self):
        self.host.sample.side_effect = [None] * 8 + [ValueError("critical")]
        with self.assertRaisesRegex(ValueError, "critical"):
            self.run_pair()
        self.assertEqual(len(self.events[-1]["missing"]), 216)

    def test_terminal_failure_never_completes(self):
        self.host.finish.side_effect = ValueError("stop")
        with self.assertRaisesRegex(ValueError, "stop"):
            self.run_pair()
        self.assertNotIn("research", [e["event"] for e in self.events])

    def test_tokenize_has_no_generation_interface(self):
        pipe = Mock()
        pipe.recv.side_effect = ["request", None]
        with patch.object(p, "prepare_request", return_value="tokens"), \
                patch.object(p, "validate_prepared") as validate, \
                patch.object(p, "fingerprint", return_value="proof"):
            p.tokenize(pipe, None, None)
        validate.assert_called_once_with("request", "tokens", None)
        pipe.send.assert_called_once_with(("token", "proof"))

    def test_research_class_and_absolute_deadline(self):
        with patch.object(p.memory, "Monitor") as monitor, patch.object(p.memory, "HostProbe"), \
                patch.object(p, "execute"), patch.object(time, "monotonic_ns", return_value=1):
            p.measure(None, Path("shim"), SimpleNamespace(config=p.diagnose.read_registration()),
                      self.events.append)
        monitor.assert_called_once_with("research", 180000000001)


if __name__ == "__main__":
    unittest.main()
