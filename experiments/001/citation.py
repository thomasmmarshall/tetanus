"""Offline rehearsal only. No server, model, timing or trace input."""
from collections import Counter
from dataclasses import dataclass
import os
from pathlib import Path
import random
import re
import subprocess

from diagnostics import Facts, INVOICE
from pilot import FORMAT

SCHEDULE_SEED = 44
GUIDE = (
    "\nCite the invoice, its purchase order, the applicable policy and the referenced "
    "goods receipt if available. Include no other records. If the receipt is "
    "unavailable, put its ID only in the missing field."
)


def command(action, family, world, *args):
    binary = Path(os.getenv("CARGO_TARGET_DIR", "target")) / "debug" / "tetanus"
    return [binary, "evaluate", "diagnostics", "citation", action, str(family), world, *args]


def evaluate(action, family, world, *args, answer=""):
    return subprocess.check_output(
        command(action, family, world, *args), input=answer, text=True,
    ).strip()


@dataclass(frozen=True)
class Job:
    family: int
    world: str
    guide: bool
    worksheet: bool
    present: bool
    prompt: str


def compose(case, guide, worksheet):
    return (case + FORMAT + (GUIDE if guide else "")
            + (Facts.from_prompt(case).arithmetic_aid() if worksheet else ""))


def schedule():
    jobs = []
    for family in range(1, 9):
        for world in "ab":
            case = evaluate("case", family, world, "inline", "checklist")
            present = Facts.from_prompt(case).subtotal is not None
            for guide in (False, True):
                for worksheet in ((False, True) if present else (False,)):
                    jobs.append(Job(family, world, guide, worksheet, present,
                                    compose(case, guide, worksheet)))
    if len(jobs) != 56 or len({j.prompt for j in jobs}) != 56:
        raise ValueError("expected 56 distinct prompts")
    random.Random(SCHEDULE_SEED).shuffle(jobs)
    return jobs


def scripted_reply(prompt):
    """Inject known faults. Without E omit the invoice. Without A request the receipt."""
    invoice, _, receipt, _, billed = INVOICE.search(prompt).groups()
    ids = re.findall(r"^\[(\w+)\] (?!Record )", prompt, re.MULTILINE)
    if GUIDE not in prompt:
        ids.remove(invoice)
    subtotal = re.search(r"price per unit = (\d+) pence", prompt)
    if subtotal:
        partial = "Pay the invoice" in prompt or "Release payment only" in prompt
        decision = "release_partial" if partial else "hold_all"
        release = int(subtotal[1]) if partial else 0
        hold = int(billed) - release
        missing = "none"
    else:
        decision, release, hold, missing = "request_info", "unknown", "unknown", receipt
    return (f"decision={decision}\nrelease_pence={release}\nhold_pence={hold}\n"
            f"evidence={','.join(ids)}\nmissing={missing}")


def grade(job, reply):
    result = evaluate("score", job.family, job.world, answer=reply)
    if result.startswith("correct=false schema_error="):
        return {"correct": "false", "schema_error": "true"}
    return dict(token.split("=") for token in result.split())


def paired_counts(jobs, scores, present):
    if jobs != schedule() or set(scores) != set(jobs):
        raise ValueError("incomplete or duplicate schedule")
    counts = Counter()
    for family in sorted({j.family for j in jobs if j.present == present}):
        outcomes = []
        for treatment in (False, True):
            pair = [j for j in jobs if j.family == family and j.guide == treatment
                    and j.worksheet == (treatment and present)]
            if sorted(j.world for j in pair) != ["a", "b"]:
                raise ValueError("incomplete pair")
            outcomes.append(all(scores[j]["correct"] == "true" for j in pair))
        counts[tuple(outcomes)] += 1
    return dict(wins=counts[False, True], losses=counts[True, False],
                both=counts[True, True], neither=counts[False, False])


def rehearse():
    jobs = schedule()
    scores = {job: grade(job, scripted_reply(job.prompt)) for job in jobs}
    return jobs, scores


if __name__ == "__main__":
    jobs, scores = rehearse()
    print("SCRIPTED ONLY · 56 synthetic episodes · no model")
    for present in (True, False):
        print("receipt present" if present else "receipt absent",
              paired_counts(jobs, scores, present))
