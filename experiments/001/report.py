"""Validate one complete development run and emit aggregate CSV only."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import statistics
import sys

from pilot import cases, evaluate


def summarize(rows, models, missing):
    expected = set(cases())
    groups = defaultdict(dict)
    pending = {m: expected.copy() for m in models}
    for r in rows:
        m, arm, i, w = (r[k] for k in ("model", "arm", "id", "world"))
        if m not in pending or (arm, i, w) not in pending[m]:
            raise ValueError("duplicate or unknown case")
        pending[m].remove((arm, i, w))
        if (type(r["correct"]) is not bool or r["correct"] != (r["failure"] == "")
                or any(type(r[k]) is not int or r[k] < 0 for k in
                       ("ms", "swap_pages", "calls", "errors", "repeats"))):
            raise ValueError("inconsistent result")
        if r["failure"] != "timeout" and (type(r["tokens"]) is not int or r["tokens"] < 0):
            raise ValueError("missing token usage")
        groups[m, arm][i, w] = r
    if any(pending.values()) or len(missing) != 2:
        raise ValueError("incomplete development data")
    for (m, arm), group in sorted(groups.items()):
        scored = {key for key, r in group.items() if r["correct"]}
        pairs = {i for i, w in scored if w == "a" and (i, "b") in scored}
        failures = Counter(f for r in group.values() for f in r["failure"].split(",") if f)
        times = sorted(r["ms"] for r in group.values())
        purchase = arm != "recall"
        yield dict(model=m, arm=arm, n=len(group), correct=len(scored),
                   pairs=len(pairs) if purchase else "",
                   changed_pairs=len(pairs - missing) if purchase else "",
                   missing_correct=sum(i in missing for i, _ in scored) if purchase else "",
                   **{k: failures[k] for k in ("schema", "decision", "amounts", "evidence",
                                               "missing", "length", "timeout", "protocol", "context", "calls", "recall")},
                   **{k + "_total": sum(r[k] for r in group.values())
                      for k in ("calls", "repeats", "errors", "invoice", "trim_valid", "trim_correct", "ms", "swap_pages")},
                   tokens_total="" if failures["timeout"] else sum(r["tokens"] for r in group.values()),
                   swap_cases=sum(r["swap_pages"] > 0 for r in group.values()),
                   median_ms=statistics.median(times), p95_ms=times[-(len(times)//20 + 1)])


if __name__ == "__main__":
    manifest = Path("experiments/baseline-models.lock").read_text().splitlines()
    resident = [s.split()[0] for s in manifest if int(s.split()[4]) < 8_000_000_000]
    absent = {i for i in range(1, 21) if "Goods receipt " not in
              evaluate("case", str(i), "a", "inline", "minimal")}
    results = list(summarize(map(json.loads, sys.stdin), resident, absent))
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
