import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pilot
from report import summarize


class Fake:
    def __init__(self, *outputs):
        self.outputs = iter(outputs)
        self.history = []

    def generate(self, messages, remaining):
        self.history.append((messages.copy(), remaining))
        return next(self.outputs)


class PilotTests(unittest.TestCase):
    def test_tool_and_score(self):
        fake = Fake(("CALL ls", 4, "stop"), ("bad", 2, "stop"))
        proc = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(b"ok 4\nD123"))
        row = dict(id=1, world="a", arm="tools-minimal", tokens=0, calls=0,
                   invoice=False, errors=0, repeats=0)
        with patch("pilot.evaluate", return_value="correct=false schema_error=bad"):
            pilot.episode(fake, row, "prompt", proc)
        self.assertEqual(proc.stdin.getvalue(), b"ls\n")
        self.assertEqual(fake.history[1][0][-1]["content"], "ok D123")
        self.assertEqual(fake.history[1][1], 252)
        self.assertEqual(row["failure"], "schema")
        self.assertFalse(row["correct"])

    def test_oversized_utf8_call_cannot_break_framing(self):
        fake = Fake(("CALL scratch-set " + "£" * 2049, 50, "stop"),
                    ("CALL budget", 3, "stop"), ("bad", 2, "stop"))
        rejected = b"unsupported virtual command"
        frames = b"error %d\n%sok 8\n22 calls" % (len(rejected), rejected)
        proc = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(frames))
        row = dict(id=1, world="a", arm="tools-minimal", tokens=0, calls=0,
                   invoice=False, errors=0, repeats=0)
        with patch("pilot.evaluate", return_value="correct=false schema_error=bad"):
            pilot.episode(fake, row, "prompt", proc)
        self.assertEqual(row["errors"], 1)
        self.assertEqual(proc.stdin.getvalue(), b"\nbudget\n")
        self.assertEqual(fake.history[2][0][-1]["content"], "ok 22 calls")

    def test_scratch_cannot_impersonate_invoice(self):
        for cmd, expected in [("scratch-get", False), ("cat D123", True)]:
            fake = Fake(("CALL scratch-set Invoice note", 5, "stop"),
                        ("CALL " + cmd, 5, "stop"), ("bad", 1, "stop"))
            proc = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(b"ok 0\nok 12\nInvoice note"))
            row = dict(id=1, world="a", arm="tools-minimal", tokens=0, calls=0,
                       invoice=False, errors=0, repeats=0)
            with patch("pilot.evaluate", return_value="correct=false schema_error=bad"):
                pilot.episode(fake, row, "prompt", proc)
            self.assertEqual(row["invoice"], expected)

    def test_trim_diagnostic_never_changes_primary(self):
        row = dict(tokens=0, arm="inline-minimal", id=1, world="a")
        with patch("pilot.evaluate", side_effect=["correct=false schema_error=bad", "correct=true"]):
            pilot.episode(Fake(("answer  \n", 2, "stop")), row, "prompt")
        self.assertTrue(row["trim_correct"])
        self.assertFalse(row["correct"])
        self.assertEqual(row["failure"], "schema")

    def test_length_cannot_pass(self):
        row = dict(tokens=0, arm="recall", id=0, correct=False)
        pilot.episode(Fake(("Tokyo", 256, "length")), row, "prompt")
        self.assertEqual(row["failure"], "length")
        self.assertFalse(row["correct"])

    def test_structured_call_is_not_truncation(self):
        body = b'{"choices":[{"message":{"tool_calls":[{}]},"finish_reason":"tool_calls"}],"usage":{"completion_tokens":7}}'
        with patch("pilot.http.client.HTTPConnection") as connection:
            response = io.BytesIO(body)
            response.status = 200
            connection.return_value.getresponse.return_value = response
            row = dict(tokens=0)
            pilot.episode(pilot.Llama(1, "test"), row, "prompt")
        self.assertEqual(row, dict(tokens=7, failure="protocol"))

    def test_clean_server_environment(self):
        with patch.dict(pilot.os.environ, {"LLAMA_ARG_CHAT_TEMPLATE": "other",
                                           "LLAMA_API_KEY": "ambient", "PATH": "bin"}, clear=True):
            self.assertEqual(pilot.server_env("local"), {"LLAMA_API_KEY": "local", "PATH": "bin"})

    def test_timeout_has_unknown_usage(self):
        with patch("pilot.swaps", return_value=0), patch.object(Fake, "generate", side_effect=TimeoutError):
            row = pilot.run(Fake(), "recall", 0, "")
        self.assertIsNone(row["tokens"])
        self.assertEqual(row["failure"], "timeout")
        self.assertFalse(row["correct"])

    def test_complete_pairs_only(self):
        rows = [dict(model="test", arm=a, id=i, world=w, correct=w != "b",
                     failure="amounts" if w == "b" else "", calls=0, repeats=0,
                     errors=0, invoice=False, trim_valid=False, trim_correct=False, tokens=1, ms=1, swap_pages=0)
                for a, i, w in pilot.cases()]
        def report(data):
            return list(summarize(data, ["test"], {2, 3}))
        self.assertEqual(len(rows), 168)
        self.assertEqual(report(rows)[0]["pairs"], 0)
        self.assertEqual(report(rows)[0]["missing_correct"], 2)
        first = next(r for r in rows if r["arm"] == "inline-checklist")
        first.update(correct=False, failure="timeout", tokens=None)
        self.assertEqual(report(rows)[0]["tokens_total"], "")
        first.update(tokens=0)  # Also suppress incomplete counts from older collectors.
        self.assertEqual(report(rows)[0]["tokens_total"], "")
        for broken in (rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                report(broken)


if __name__ == "__main__":
    unittest.main()
