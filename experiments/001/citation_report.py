"""Regrade a complete local citation run and write aggregate JSON only."""
from collections import Counter, defaultdict
import json
import sys

from citation import grade, schedule
from pilot import MAX_CALLS


FIELDS = ("decision", "amounts", "evidence", "missing")
IDENTITY = ("family", "world", "guide", "worksheet", "present", "prompt")
FORCED_STOPS = ("calls", "context", "length", "protocol", "timeout")
COUNTERS = ("calls", "repeats", "errors", "ms", "swap_pages", "swap_increased")
ROW_KEYS = {*IDENTITY, *COUNTERS, "reply", "failure", "tokens"}


def validate(row, job):
    label = f"family {job.family} world {job.world} E={int(job.guide)} A={int(job.worksheet)}"
    if not isinstance(row, dict) or row.keys() != ROW_KEYS:
        raise ValueError(f"{label}: unexpected row fields")
    for key in IDENTITY:
        expected = getattr(job, key)
        if type(row[key]) is not type(expected) or row[key] != expected:
            raise ValueError(f"{label}: wrong episode identity or order")
    failure, reply = row["failure"], row["reply"]
    if not ((failure == "" and type(reply) is str)
            or (failure in FORCED_STOPS and reply is None)):
        raise ValueError(f"{label}: inconsistent reply and failure")
    for key in ("calls", "repeats", "errors", "ms", "swap_pages"):
        if type(row[key]) is not int or row[key] < 0:
            raise ValueError(f"{label}: invalid {key}")
    if type(row["swap_increased"]) is not bool or row["swap_increased"] != (row["swap_pages"] > 0):
        raise ValueError(f"{label}: inconsistent swap increase flag")
    calls = row["calls"]
    if (calls > MAX_CALLS or row["repeats"] > max(0, calls - 1) or row["errors"] > calls
            or (failure == "calls" and calls != MAX_CALLS)):
        raise ValueError(f"{label}: inconsistent tool counters")
    tokens = row["tokens"]
    if failure == "timeout":
        if tokens is not None:
            raise ValueError(f"{label}: timeout token usage must be unknown")
    elif type(tokens) is not int or tokens < 0 or tokens > 256:
        raise ValueError(f"{label}: invalid token usage")


def policy(prompt):
    _, _, line = prompt.partition("] Payment policy ")
    # Read the visible policy even when a missing receipt makes outcomes identical.
    if not line:
        raise ValueError("fixture lacks the visible policy record")
    clause = line.splitlines()[0].partition(". ")[2]
    if clause.startswith(("Withhold the entire invoice", "Authorize payment only once")):
        return "hold_all"
    if clause.startswith(("Pay the invoice for the units", "Release payment only for documented")):
        return "release_partial"
    raise ValueError("unexpected visible policy clause")


def classify(job, row):
    if row["failure"]:
        return {"status": "forced_stop", "fields": frozenset(), "omitted": 0, "extra": 0}
    score = grade(job, row["reply"])
    if "schema_error" in score:
        return {"status": "invalid", "fields": frozenset(), "omitted": 0, "extra": 0}
    fields = frozenset(key for key in FIELDS if score[key] == "true")
    if (score["correct"] == "true") != (len(fields) == len(FIELDS)):
        raise ValueError("inconsistent strict scorer output")
    return {"status": "valid", "fields": fields,
            "omitted": int(score["omitted"]), "extra": int(score["extra"])}


def costs(rows):
    known = [row["tokens"] for row in rows if row["tokens"] is not None]
    return {"episodes": len(rows), **{key: sum(row[key] for row in rows) for key in COUNTERS},
            "known_tokens": sum(known), "episodes_with_unknown_tokens": len(rows) - len(known)}


def paired(worlds, required):
    passed = {(family, world) for (family, world), score in worlds.items()
              if score["status"] == "valid" and required <= score["fields"]}
    return {family for family, world in passed if world == "a" and (family, "b") in passed}


def contrast(baseline, treatment, eligible):
    wins = len(treatment - baseline)
    losses = len(baseline - treatment)
    return {"pairs": eligible, "wins": wins, "losses": losses,
            "both": len(baseline & treatment), "neither": eligible - len(baseline | treatment),
            "net": wins - losses}


def summarize_group(entries):
    masks = Counter()
    failures = Counter()
    for row, score in entries:
        status = score["status"]
        if status == "valid":
            mask = "+".join(field for field in FIELDS if field in score["fields"])
            masks[mask or "no_fields"] += 1
            failures.update(set(FIELDS) - score["fields"])
        else:
            masks[status] += 1
            failures["schema" if status == "invalid" else row["failure"]] += 1
    return {"cost": costs([row for row, _ in entries]), "masks": dict(masks),
            "failures": dict.fromkeys((*FIELDS, "schema", *FORCED_STOPS), 0) | dict(failures),
            "evidence_omissions": sum(score["omitted"] for _, score in entries),
            "evidence_extras": sum(score["extra"] for _, score in entries)}


def report(rows):
    """Accept only a complete run in the frozen execution order."""
    jobs = schedule()
    if len(rows) != len(jobs):
        raise ValueError(f"expected {len(jobs)} physical episodes")
    for row, job in zip(rows, jobs):
        validate(row, job)

    worlds = defaultdict(dict)
    groups = defaultdict(list)
    for job, row in zip(jobs, rows):
        arm = (job.present, job.guide, job.worksheet)
        score = classify(job, row)
        worlds[arm][job.family, job.world] = score
        groups[arm, policy(job.prompt)].append((row, score))

    metrics = {"strict": frozenset(FIELDS), "evidence_only": {"evidence"},
               "amounts": {"amounts"}, "all_except_evidence": set(FIELDS) - {"evidence"}}
    pairs = {arm: {label: paired(values, required) for label, required in metrics.items()}
             for arm, values in worlds.items()}

    def compare(present, control, treatment, metric):
        return contrast(pairs[(present, *control)][metric], pairs[(present, *treatment)][metric],
                        len(worlds[(present, *control)]) // 2)

    baseline, evidence, amounts, combined = (False, False), (True, False), (False, True), (True, True)
    strict_e_without_a = compare(True, baseline, evidence, "strict")
    strict_e_with_a = compare(True, amounts, combined, "strict")
    combined_base = pairs[(True, *baseline)]["strict"] | pairs[(False, *baseline)]["strict"]
    combined_end = pairs[(True, *combined)]["strict"] | pairs[(False, *evidence)]["strict"]
    return {
        "comparisons": {
            "present_strict_combined": compare(True, baseline, combined, "strict"),
            "present_evidence_e_without_a": compare(True, baseline, evidence, "evidence_only"),
            "present_evidence_e_with_a": compare(True, amounts, combined, "evidence_only"),
            "present_amounts_a_without_e": compare(True, baseline, amounts, "amounts"),
            "present_amounts_a_with_e": compare(True, evidence, combined, "amounts"),
            "present_strict_e_without_a": strict_e_without_a,
            "present_strict_e_with_a": strict_e_with_a,
            "present_strict_e_interaction": strict_e_with_a["net"] - strict_e_without_a["net"],
            "absent_e": {metric: compare(False, baseline, evidence, metric) for metric in metrics},
            "all_strict_combined": contrast(combined_base, combined_end, len({job.family for job in jobs})),
        },
        "arms": [
            {"present": present, "guide": guide, "worksheet": worksheet,
             "pairs": len(worlds[present, guide, worksheet]) // 2,
             "passing_pairs": {label: len(families) for label, families in counts.items()},
             "policies": {name: summarize_group(groups[(present, guide, worksheet), name])
                          for name in ("hold_all", "release_partial")}}
            for (present, guide, worksheet), counts in sorted(pairs.items())
        ],
        "cost": costs(rows),
    }


if __name__ == "__main__":
    print(json.dumps(report([json.loads(line) for line in sys.stdin]), indent=2, sort_keys=True))
