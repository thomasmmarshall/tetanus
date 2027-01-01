import io
import json
import re
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import diagnostics as d
from diagnostics_report import summarize
import pilot
from test_pilot import Fake


PURCHASE = """[D321] Invoice D321 references order D123, receipt D234 and the sole applicable policy D456. It bills 10 units at 3000 pence per unit, totaling 30000 pence. No tax, other receipts or previous payments.
[D234] Goods receipt D234 confirms 8 units received against order D123.
[D456] Payment policy D456. Withhold the entire invoice until receipt confirms the full ordered quantity.
"""


def aggregate_rows():
    for arm, i, world in d.jobs():
        retrieval = arm in d.TOOLS
        yield dict(pilot.new_row(arm, i, world), missing_receipt=i in {2, 3},
                   correct=world == "a", calls=int(retrieval), read=retrieval, copied=retrieval,
                   failure="" if world == "a" else "amounts", ms=10, swap_pages=0)


class DiagnosticsTests(unittest.TestCase):
    def test_fixed_jobs(self):
        entries = d.jobs()
        self.assertEqual(len(set(entries)), 104)
        self.assertTrue(all(arm != d.GATE for arm, *_ in entries[:64]))
        self.assertTrue(all(arm == d.GATE for arm, *_ in entries[64:]))

    def test_policy_neutral_arithmetic_and_tool_prompt(self):
        hold = d.Facts.from_prompt(PURCHASE)
        partial = d.Facts.from_prompt(PURCHASE.replace(
            "Withhold the entire invoice until receipt confirms the full ordered quantity.",
            "Pay for confirmed units and hold the remainder.",
        ))
        self.assertEqual(hold.arithmetic_aid(), partial.arithmetic_aid())
        self.assertIn("24000 pence", hold.arithmetic_aid())
        self.assertIn("6000 pence", hold.arithmetic_aid())
        self.assertNotIn("policy D456", hold.arithmetic_aid())
        without_receipt = "\n".join(line for line in PURCHASE.splitlines() if "Goods receipt" not in line)
        self.assertEqual(d.Facts.from_prompt(without_receipt).arithmetic_aid(), "")
        for example in (False, True):
            prompt = hold.retrieve_prompt(example)
            self.assertIn("D321", prompt)
            self.assertNotIn("30000", re.findall(r"\b[0-9]+\b", prompt))
            self.assertNotIn(hold.text, prompt)
        self.assertEqual(hold.retrieve_prompt(False) + d.EXAMPLE, hold.retrieve_prompt(True))

    def test_tool_success_requires_exact_target_cat_and_copy(self):
        facts = d.Facts.from_prompt(PURCHASE)
        result = facts.text.encode()
        cases = [
            ("scratch-get", b"ok", result, "30000", False, True),
            ("cat D123", b"ok", result, "30000", False, True),
            ("cat D321", b"error", result, "30000", False, True),
            ("cat D321", b"ok", b"Invoice D321", "30000", False, True),
            ("cat D321", b"ok", result, "30000 pence", True, False),
            ("cat D321", b"ok", result, "30000\n", True, True),
        ]
        for cmd, status, body, reply, read, copied in cases:
            with self.subTest(cmd=cmd, status=status, reply=reply, expected_read=read):
                tool = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(
                    b"%s %d\n%s" % (status, len(body), body)))
                fake = Fake(("CALL " + cmd, 4, "stop"), (reply, 2, "stop"))
                row = dict(pilot.new_row("retrieve-example", 1, "a"), read=False, copied=False)
                pilot.episode(fake, row, facts.retrieve_prompt(True), tool,
                              grade=facts.grade_copy, observe=facts.observe)
                self.assertEqual(row["read"], read)
                self.assertEqual(row["copied"], copied)
                self.assertEqual(row["correct"], read and copied)

    def test_chat_payload_changes_only_by_static_grammar(self):
        response = dict(choices=[dict(message=dict(content=""), finish_reason="stop")],
                        usage=dict(completion_tokens=1))
        payloads = []
        with patch("pilot.http.client.HTTPConnection") as connection:
            for grammar in (None, d.ANSWER_GRAMMAR):
                stream = io.BytesIO(json.dumps(response).encode())
                stream.status = 200
                connection.return_value.getresponse.return_value = stream
                pilot.Llama(1, "test", grammar).generate([{"role": "user", "content": PURCHASE}], 256)
                payloads.append(json.loads(connection.return_value.request.call_args.args[2]))
        self.assertNotIn("grammar", payloads[0])
        self.assertEqual(payloads[1].pop("grammar"), d.ANSWER_GRAMMAR)
        self.assertEqual(payloads[0], payloads[1])
        self.assertNotIn("D321", d.ANSWER_GRAMMAR)
        self.assertNotIn("30000", d.ANSWER_GRAMMAR)

    def test_aggregate_requires_complete_families_and_verified_reads(self):
        rows = list(aggregate_rows())
        results = {r["arm"]: r for r in summarize(rows)}
        self.assertEqual(results[d.GATE]["correct_worlds"], 20)
        self.assertEqual(results[d.GATE]["pairs"], 0)
        self.assertEqual(results[d.GATE]["missing_correct"], 2)
        self.assertEqual(results[d.GATE]["amounts"], 20)
        self.assertEqual(results["retrieve-example"]["correct_worlds"], 8)
        self.assertEqual(results["retrieve-example"]["target_reads"], 8)
        for broken in (rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                list(summarize(broken))
        target = next(r for r in rows if r["arm"] == "retrieve-example")
        target["read"] = False
        with self.assertRaisesRegex(ValueError, "requires target read"):
            list(summarize(rows))


    def test_aggregate_rejects_reads_without_successful_calls(self):
        rows = list(aggregate_rows())
        target = next(row for row in rows if row["arm"] == "retrieve-example")
        for calls, errors in ((0, 0), (1, 1), (3, 3)):
            with self.subTest(calls=calls, errors=errors):
                target.update(calls=calls, errors=errors)
                with self.assertRaisesRegex(ValueError, "requires a successful tool call"):
                    list(summarize(rows))
        target.update(calls=2, errors=1, repeats=1)
        example = next(row for row in summarize(rows) if row["arm"] == "retrieve-example")
        self.assertEqual(example["target_reads"], 8)

    def test_aggregate_rejects_impossible_tool_counters(self):
        rows = list(aggregate_rows())
        target = next(row for row in rows if row["arm"] == "retrieve-example")
        counters = (
            dict(calls=0, errors=0, repeats=1),
            dict(calls=1, errors=2, repeats=0),
            dict(calls=1, errors=0, repeats=1),
            dict(calls=pilot.MAX_CALLS + 1, errors=0, repeats=0),
        )
        for counter in counters:
            with self.subTest(counter=counter):
                target.update(counter)
                with self.assertRaisesRegex(ValueError, "inconsistent tool call counts"):
                    list(summarize(rows))


if __name__ == "__main__":
    unittest.main()
