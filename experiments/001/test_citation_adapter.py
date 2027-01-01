from dataclasses import asdict
import signal
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

import citation
import citation_adapter as adapter
import pilot


class Backend:
    def __init__(self, *outputs):
        self.outputs = iter(outputs)
        self.history = []

    def generate(self, messages, remaining):
        self.history.append((messages.copy(), remaining))
        output = next(self.outputs)
        if isinstance(output, BaseException):
            raise output
        return output


class CitationAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.job = next(j for j in citation.schedule() if j.guide and j.worksheet)

    def test_raw_answer_and_fields(self):
        answer = citation.scripted_reply(self.job.prompt) + " \n"
        backend = Backend((answer, 7, "stop"))
        row = adapter.run_episode(backend, self.job)
        self.assertEqual(
            row,
            dict(**asdict(self.job), reply=answer, failure="", tokens=7,
                 calls=0, repeats=0, errors=0, ms=row["ms"]),
        )
        self.assertGreaterEqual(row["ms"], 0)
        self.assertEqual(backend.history, [([dict(role="user", content=self.job.prompt)], 256)])
        self.assertEqual(citation.grade(self.job, row["reply"]),
                         {"correct": "false", "schema_error": "true"})

    def test_real_tools_and_fresh_state(self):
        first = Backend(("CALL scratch-set marker", 4, "stop"),
                        ("CALL scratch-get", 3, "stop"),
                        ("CALL scratch-get", 3, "stop"),
                        ("", 0, "stop"))
        row = adapter.run_episode(first, self.job)
        self.assertEqual((row["calls"], row["repeats"], row["errors"], row["tokens"]),
                         (3, 1, 0, 10))
        self.assertEqual(row["reply"], "")
        self.assertEqual(first.history[-1][0][-1]["content"], "ok marker")
        self.assertEqual(first.history[-1][1], 246)

        second = Backend(("CALL scratch-get", 3, "stop"), ("bad", 2, "stop"))
        adapter.run_episode(second, self.job)
        self.assertEqual(second.history[0], ([dict(role="user", content=self.job.prompt)], 256))
        self.assertNotIn("marker", second.history[1][0][-1]["content"])

    def test_forced_stops_do_not_save_answer(self):
        for output, expected, tokens in (
            (("partial", 256, "length"), "length", 256),
            (("ignored", 2, "tool_calls"), "protocol", 2),
            (pilot.ContextLimit(), "context", 0),
        ):
            with self.subTest(expected=expected):
                row = adapter.run_episode(Backend(output), self.job)
                self.assertEqual((row["reply"], row["failure"], row["tokens"]),
                                 (None, expected, tokens))

        row = adapter.run_episode(Backend(*[("CALL budget", 1, "stop")] * 25), self.job)
        self.assertEqual((row["reply"], row["failure"], row["calls"], row["tokens"]),
                         (None, "calls", 24, 25))

    def test_episode_alarm_restores_handler(self):
        class ExpiringBackend:
            def generate(self, messages, remaining):
                signal.raise_signal(signal.SIGALRM)

        handler = signal.getsignal(signal.SIGALRM)
        row = adapter.run_episode(ExpiringBackend(), self.job)
        self.assertEqual((row["reply"], row["failure"], row["tokens"]),
                         (None, "timeout", None))
        self.assertEqual(signal.alarm(0), 0)
        self.assertEqual(signal.getsignal(signal.SIGALRM), handler)

    def test_alarm_kills_and_reaps_stuck_dispatcher(self):
        original = subprocess.Popen
        processes = []

        def start(*args, **kwargs):
            proc = original(*args, **kwargs)
            processes.append(proc)
            return proc

        class ExpiringBackend:
            def generate(self, messages, remaining):
                signal.raise_signal(signal.SIGALRM)

        args = [sys.executable, "-c", "import time; time.sleep(10)"]
        started = time.monotonic()
        with patch("citation.command", return_value=args), patch("subprocess.Popen", side_effect=start):
            row = adapter.run_episode(ExpiringBackend(), self.job)
        self.assertEqual(row["failure"], "timeout")
        self.assertEqual(processes[0].returncode, -signal.SIGKILL)
        self.assertLess(time.monotonic() - started, 5)

    def test_alarm_preserves_dispatcher_failure(self):
        original = subprocess.Popen
        processes = []

        def start(*args, **kwargs):
            proc = original(*args, **kwargs)
            processes.append(proc)
            return proc

        class ExpiringBackend:
            def generate(self, messages, remaining):
                processes[0].wait(timeout=5)
                signal.raise_signal(signal.SIGALRM)

        args = [sys.executable, "-c", "raise SystemExit(7)"]
        with patch("citation.command", return_value=args), patch("subprocess.Popen", side_effect=start):
            with self.assertRaises(subprocess.CalledProcessError) as error:
                adapter.run_episode(ExpiringBackend(), self.job)
        self.assertEqual(error.exception.returncode, 7)

    def test_infrastructure_failure_propagates(self):
        with self.assertRaisesRegex(TimeoutError, "socket"):
            adapter.run_episode(Backend(TimeoutError("socket")), self.job)
        for tokens in (-1, True, 0.5, "1", 257):
            with self.subTest(tokens=tokens), self.assertRaisesRegex(ValueError, "token count"):
                adapter.run_episode(Backend(("answer", tokens, "stop")), self.job)


if __name__ == "__main__":
    unittest.main()
