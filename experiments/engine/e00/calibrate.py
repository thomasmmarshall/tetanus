"""Offline E00 schedule and paired latency analysis. Never launches inference."""

import csv
import json
import math
import random
import statistics
import sys

FIELDS = ("workload", "block", "arm", "request", "elapsed_ns", "swap_before",
          "swap_after", "pressure", "status")


def schedule():
    for workload in ("pp512", "tg128"):
        orders = ["AB", "BA"] * 5
        random.Random(17).shuffle(orders)
        for block, order in enumerate(orders, 1):
            for arm in order:
                for request in range(6):
                    yield workload, str(block), arm, str(request)


def summarize(pairs):
    ratios = [a / b for a, b in pairs]
    logs = list(map(math.log, ratios))
    rng = random.Random(23)
    draws = sorted(math.exp(statistics.mean(rng.choices(logs, k=10)))
                   for _ in range(10000))
    low, high = draws[249], draws[9749]
    return dict(block_ratios=ratios, geometric_mean=math.exp(statistics.mean(logs)),
                median=statistics.median(ratios), empirical_p95=max(ratios),
                interval=[low, high], false_gain_blocks=sum(r >= 1.10 for r in ratios),
                resolved=1 / 1.10 < low <= 1 <= high < 1.10)


def analyze(stream):
    reader = csv.reader(stream, strict=True)
    if next(reader, None) != list(FIELDS):
        raise ValueError("unexpected header")
    times = {}
    flags = {}
    previous_after = 0
    for key in schedule():
        row = next(reader, [])
        if len(row) != len(FIELDS) or tuple(row[:4]) != key:
            raise ValueError(f"expected {key}")
        workload, block, arm, request = key
        elapsed, before, after = map(int, row[4:7])
        pressure, status = row[7:]
        if not (0 < elapsed < 2**63 and previous_after <= before <= after < 2**64):
            raise ValueError(f"invalid duration or swap counters at {key}")
        previous_after = after
        if pressure not in ("normal", "elevated") or status != "ok":
            raise ValueError(f"stopped at {key}")
        if after > before or pressure == "elevated":
            flags.setdefault(workload, []).append(dict(block=block, arm=arm,
                request=request, swap_pages=after - before, pressure=pressure))
        if request != "0":
            times.setdefault((workload, block, arm), []).append(elapsed)
    if next(reader, None) is not None:
        raise ValueError("extra records")
    result = {}
    for workload in ("pp512", "tg128"):
        pairs = [[statistics.mean(times[workload, str(i), arm]) for arm in "AB"]
                 for i in range(1, 11)]
        flagged = flags.get(workload, [])
        affected = {int(event["block"]) for event in flagged}
        stats = summarize(pairs)
        stats.update(flags=flagged, arm_means_ns=pairs,
                     clean_blocks=[i for i in range(1, 11) if i not in affected],
                     ready=stats["resolved"] and not flagged)
        result[workload] = stats
    return result


if __name__ == "__main__":
    if sys.argv[1:] == ["schedule"]:
        writer = csv.writer(sys.stdout)
        writer.writerow(FIELDS)
        for key in schedule():
            writer.writerow((*key, "", "", "", "", ""))
    elif sys.argv[1:] == ["analyze"]:
        print(json.dumps(analyze(sys.stdin), indent=2))
    else:
        sys.exit("usage: calibrate.py schedule | analyze")
