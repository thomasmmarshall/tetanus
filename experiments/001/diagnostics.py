"""Run the frozen Phase 2A comparisons on a physical Mac from the repository root."""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import json
import random
import re
import signal
import subprocess as sp
import sys

import pilot


MODEL = "qwen3-4b"
INLINE = ("format-free", "format-grammar", "arithmetic-supplied")
TOOLS = ("retrieve-no-example", "retrieve-example")
GATE = "gate-grammar"
ARMS = (*INLINE, *TOOLS, GATE)
ANSWER_GRAMMAR = r'''
root ::= (paid | missing | call) "\n"?
paid ::= "decision=" ("release_partial" | "hold_all") "\nrelease_pence=" amount "\nhold_pence=" amount "\nevidence=" evidence "\nmissing=none"
missing ::= "decision=request_info\nrelease_pence=unknown\nhold_pence=unknown\nevidence=" evidence "\nmissing=" id
amount ::= [0-9]+
id ::= [A-Za-z0-9]{2,8}
evidence ::= id ("," id)*
call ::= "CALL " [^\r\n]+
'''.strip()
EXAMPLE = (
    "\nExample with a different invoice:\n"
    "Assistant: CALL cat X0\n"
    "Tool result: ok Invoice X0 totals 987654321 pence.\n"
    "Assistant: 987654321"
)
INVOICE = re.compile(
    r"^\[(\w+)\] (Invoice \1 references order \w+, receipt (\w+) "
    r"and the sole applicable policy \w+\. It bills \d+ units at (\d+) pence per unit, "
    r"totaling (\d+) pence\.[^\n]*)$", re.MULTILINE,
)


@dataclass(frozen=True)
class Facts:
    invoice: str
    text: str
    billed: int
    subtotal: int | None

    @classmethod
    def from_prompt(cls, prompt):
        match = INVOICE.search(prompt)
        if match is None:
            raise ValueError("expected a synthetic purchase invoice")
        invoice, text, receipt, unit_pence, billed = match.groups()
        received = re.search(
            rf"^\[{re.escape(receipt)}\] Goods receipt {re.escape(receipt)} confirms (\d+) units ",
            prompt, re.MULTILINE,
        )
        subtotal = int(received[1]) * int(unit_pence) if received else None
        if subtotal is None and f"[{receipt}]" in prompt:
            raise ValueError("expected a synthetic goods receipt")
        return cls(invoice, text, int(billed), subtotal)

    def arithmetic_aid(self):
        if self.subtotal is None:
            return ""
        return (
            "\nArithmetic worksheet before policy is applied: confirmed units multiplied by "
            f"the price per unit = {self.subtotal} pence. Billed total minus that product = "
            f"{self.billed - self.subtotal} pence."
        )

    def retrieve_prompt(self, example):
        return (
            f"Read invoice {self.invoice} using the virtual command cat <record ID>. "
            "To call the tool, reply with only CALL followed by a space and the command. "
            "Wait for the result, then reply with only the billed total in pence as a "
            "decimal integer. No units, prose or Markdown."
        ) + (EXAMPLE if example else "")

    def observe(self, row, cmd, result):
        row["read"] |= cmd == f"cat {self.invoice}" and result == f"ok {self.text}"

    def grade_copy(self, row, reply):
        row["copied"] = reply in (str(self.billed), f"{self.billed}\n")
        row["correct"] = row["read"] and row["copied"]
        row["failure"] = ",".join(
            label for label, passed in (("read", row["read"]), ("copy", row["copied"]))
            if not passed
        )


def evaluate(group, *args, answer=""):
    return pilot.evaluate("diagnostics", group, *args, answer=answer)


def run(backends, arm, i, world):
    group = "gate" if arm == GATE else "probe"
    pair = str(i)
    purchase = evaluate(group, "case", pair, world, "inline", "checklist")
    facts = Facts.from_prompt(purchase)
    row = pilot.new_row(arm, i, world)
    row.update(missing_receipt=facts.subtotal is None, read=False, copied=False)
    if arm in TOOLS:
        prompt = facts.retrieve_prompt(arm == "retrieve-example")
        grade = facts.grade_copy
        observe = facts.observe
    else:
        prompt = purchase + pilot.FORMAT
        if arm == "arithmetic-supplied":
            prompt += facts.arithmetic_aid()
        grade = partial(pilot.score_purchase, evaluator=partial(evaluate, group))
        observe = None
    backend = backends[arm != "format-free" and arm not in TOOLS]
    session = sp.Popen(pilot.CLI + ["diagnostics", group, "tools", pair, world],
                       stdin=sp.PIPE, stdout=sp.PIPE)
    return pilot.timed_episode(backend, row, prompt, session, grade=grade, observe=observe)


def jobs():
    probe = [(arm, i, world) for arm in INLINE for i in range(1, 9) for world in "ab"]
    probe.extend((arm, i, "a") for arm in TOOLS for i in range(1, 9))
    gate = [(GATE, i, world) for i in range(1, 21) for world in "ab"]
    random.Random(42).shuffle(probe)
    random.Random(43).shuffle(gate)
    return probe + gate


def main():
    signal.signal(signal.SIGALRM, pilot.timeout)
    before = pilot.swaps()
    completed = 0
    try:
        with pilot.server(MODEL) as free:
            grammar = pilot.Llama(free.port, free.key, ANSWER_GRAMMAR)
            for job in jobs():
                print(json.dumps(run((free, grammar), *job)), flush=True)
                completed += 1
    finally:
        print(f"{MODEL} completed {completed}/{len(jobs())} episodes. "
              f"Whole run swap-out page delta {pilot.swaps() - before}.", file=sys.stderr)


if __name__ == "__main__":
    main()
