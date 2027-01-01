"""Post hoc summaries of the two retained development runs. No model calls."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import sys

import citation_report
import diagnostics_report


def audit(diagnostics, rows):
    root = Path(__file__).parent
    with (root / "diagnostics.csv").open() as stream:
        expected = list(csv.DictReader(stream))
    observed = [{k: str(v) for k, v in item.items()} for item in diagnostics_report.summarize(diagnostics)]
    if observed != expected or citation_report.report(rows) != json.loads(
            (root / "citation-results.json").read_text()):
        raise ValueError("retained runs disagree with published aggregates")

    groups = defaultdict(Counter)
    pairs = defaultdict(list)
    for row in diagnostics:
        if row["arm"] not in ("format-grammar", "arithmetic-supplied", "gate-grammar"):
            continue
        key = row["arm"] + (" absent" if row["missing_receipt"] else " present")
        failures = set(row["failure"].split(","))
        if failures - {"", "decision", "amounts", "missing", "evidence"}:
            raise ValueError("unexpected invalid or stopped reply")
        pairs[key, row["id"]].append("decision" not in failures)

    for row in rows:
        prompt = row["prompt"]
        arm = ("E" if row["guide"] else "") + ("A" if row["worksheet"] else "")
        key = (arm or "baseline") + (" present" if row["present"] else " absent")
        fields = dict(line.split("=", 1) for line in row["reply"].splitlines())
        records = dict(re.findall(r"^\[(\w+)\] (Invoice|Purchase order|Goods receipt|Payment policy) ",
                                  prompt, re.MULTILINE))
        if len(records) != 3 + row["present"]:
            raise ValueError("unexpected record count")
        cited = set(fields["evidence"].split(","))
        if not cited <= records.keys():
            raise ValueError("unexpected extra record")
        for record in records.keys() - cited:
            groups[key]["omit " + records[record]] += 1
        policy = citation_report.policy(prompt)
        target = policy if row["present"] else "request_info"
        answer = fields["decision"]
        groups[key][target + " -> " + answer] += 1
        pairs[key, row["family"]].append(answer == target)

    for (key, _), values in pairs.items():
        if len(values) != 2:
            raise ValueError("incomplete pair")
        groups[key].update(worlds=2, correct=sum(values), pairs=1, both=int(all(values)))
    return groups


if __name__ == "__main__":
    with open(sys.argv[1]) as older, open(sys.argv[2]) as newer:
        print(json.dumps(audit(list(map(json.loads, older)), list(map(json.loads, newer))),
                         sort_keys=True, indent=2))
