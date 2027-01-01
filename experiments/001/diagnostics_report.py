"""Validate one frozen Phase 2A development run and emit aggregate CSV."""
from collections import Counter, defaultdict
import csv
import json
from statistics import median
import sys

from diagnostics import ARMS, GATE, TOOLS, jobs
from pilot import MAX_CALLS


FAILURES = ("schema", "decision", "amounts", "evidence", "missing", "read", "copy",
            "length", "timeout", "protocol", "context", "calls")
COMPARISONS = {
    "format-grammar": "format-free",
    "arithmetic-supplied": "format-grammar",
    "retrieve-example": "retrieve-no-example",
}


def summarize(rows):
    pending = set(jobs())
    groups = defaultdict(dict)
    missing = {"probe": {}, "gate": {}}
    for row in rows:
        arm, i, world = (row[k] for k in ("arm", "id", "world"))
        key = (arm, i, world)
        if key not in pending:
            raise ValueError("duplicate or unknown episode")
        pending.remove(key)
        failure = row["failure"]
        if (any(type(row[k]) is not bool for k in
                ("correct", "missing_receipt", "read", "copied", "trim_valid", "trim_correct"))
                or row["correct"] != (failure == "")
                or (failure and not set(failure.split(",")).issubset(FAILURES))
                or any(type(row[k]) is not int or row[k] < 0 for k in
                       ("calls", "repeats", "errors", "ms", "swap_pages"))):
            raise ValueError("inconsistent episode result")
        calls, errors, repeats = (row[k] for k in ("calls", "errors", "repeats"))
        if calls > MAX_CALLS or errors > calls or repeats > max(0, calls - 1):
            raise ValueError("inconsistent tool call counts")
        if row["read"] and calls <= errors:
            raise ValueError("target read requires a successful tool call")
        tokens = row["tokens"]
        token_type = type(None) if failure == "timeout" else int
        if type(tokens) is not token_type or (tokens is not None and tokens < 0):
            raise ValueError("invalid token usage")
        if arm in TOOLS and row["correct"] != (row["read"] and row["copied"]):
            raise ValueError("copy success requires target read")
        subset = missing["gate" if arm == GATE else "probe"]
        if row["missing_receipt"] != subset.setdefault(i, row["missing_receipt"]):
            raise ValueError("receipt availability changed within a family")
        groups[arm][i, world] = row
    if pending or any(sum(subset.values()) != 2 for subset in missing.values()):
        raise ValueError("incomplete development data")

    def paired(scored):
        return {i for i, w in scored if w == "a" and (i, "b") in scored}

    def success(arm):
        scored = {key for key, row in groups[arm].items() if row["correct"]}
        return {i for i, _ in scored} if arm in TOOLS else paired(scored)

    def valid(group, field=None):
        invalid = {"schema", "length", "timeout", "protocol", "context", "calls", field}
        return {key for key, row in group.items() if invalid.isdisjoint(row["failure"].split(","))}

    for arm in ARMS:
        group = groups[arm].values()
        absent = missing["gate" if arm == GATE else "probe"]
        outcomes = success(arm)
        primary = outcomes
        base_arm = COMPARISONS.get(arm)
        if base_arm:
            base = success(base_arm)
            if arm == "arithmetic-supplied":
                base = {i for i in base if not absent[i]}
                primary = {i for i in primary if not absent[i]}
        failures = Counter(f for row in group for f in row["failure"].split(",") if f)
        times = sorted(row["ms"] for row in group)
        purchase = arm not in TOOLS
        yield dict(
            arm=arm, worlds=len(group), correct_worlds=sum(row["correct"] for row in group),
            pairs=len(outcomes) if purchase else "",
            changed_pairs=sum(not absent[i] for i in outcomes) if purchase else "",
            missing_correct=sum(row["correct"] and row["missing_receipt"] for row in group)
            if purchase else "",
            schema_valid=len(valid(groups[arm])) if purchase else "",
            changed_decision_pairs=sum(not absent[i] for i in paired(valid(groups[arm], "decision")))
            if purchase else "",
            changed_amount_pairs=sum(not absent[i] for i in paired(valid(groups[arm], "amounts")))
            if purchase else "",
            target_reads=sum(row["read"] for row in group) if not purchase else "",
            exact_copies=sum(row["copied"] for row in group) if not purchase else "",
            paired_gain=len(primary - base) if base_arm else "",
            paired_loss=len(base - primary) if base_arm else "",
            **{k: failures[k] for k in FAILURES},
            **{k + "_total": sum(row[k] for row in group)
               for k in ("calls", "repeats", "errors", "trim_valid", "trim_correct", "ms", "swap_pages")},
            tokens_total="" if failures["timeout"] else sum(row["tokens"] for row in group),
            median_ms=median(times), p95_ms=times[-(len(times) // 20 + 1)],
            swap_cases=sum(row["swap_pages"] > 0 for row in group),
        )


if __name__ == "__main__":
    results = list(summarize(map(json.loads, sys.stdin)))
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
