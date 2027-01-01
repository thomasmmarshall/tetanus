"""Independent outcomes for the completed Study 002 matched development grid."""
from collections import Counter, defaultdict

from development import LOGIC, contrasts, join, paired, prepare_archives, roster, table
from harness.matched import FinalStop, summarize

ARMS = ("instruct", "thinking-128", "thinking-512")
COMPARISONS = (("thinking-512", "instruct"), ("thinking-128", "instruct"),
               ("thinking-512", "thinking-128"))


def _depths(cases, text):
    logic = {case.id: case.expected for case in cases if case.family in LOGIC}
    depths = {}
    for ident, query, opposite in table(text, "id query_depth opposite_depth"):
        values = tuple(None if value == "-" else int(value) for value in (query, opposite))
        present = tuple(value is not None for value in values)
        label = {(True, False): "YES", (False, True): "NO",
                 (True, True): "BOTH", (False, False): "UNKNOWN"}[present]
        if (logic.pop(ident, None) != label
                or any(value is not None and value < 0 for value in values)):
            raise ValueError("invalid proof depths")
        depths[ident] = values
    if logic:
        raise ValueError("missing proof depths")
    return depths


def _logic_baselines(text):
    rules = ("always-both", "always-no", "always-unknown", "always-yes",
             "direct-fact", "predicate-overlap")
    variants = ("all", "original", "decisive", "irrelevant", "distractor",
                "decisive-pair", "irrelevant-pair", "distractor-pair")
    baseline = defaultdict(dict)
    for rule, variant, correct, total in table(text, "baseline variant correct total"):
        correct, total = int(correct), int(total)
        if (rule not in rules or variant not in variants or rule in baseline[variant]
                or total != (24 if variant == "all" else 6) or not 0 <= correct <= total):
            raise ValueError("invalid deduction baseline")
        baseline[variant][rule] = {"correct": correct, "total": total}
    if set(baseline) != set(variants) or any(len(group) != len(rules) for group in baseline.values()):
        raise ValueError("missing deduction baseline")
    return dict(baseline)


def _cross_tab(units, first, second):
    counts = dict.fromkeys(("both_correct", "first_only", "second_only", "neither"), 0)
    names = {(True, True): "both_correct", (True, False): "first_only",
             (False, True): "second_only", (False, False): "neither"}
    for ids in units:
        flags = tuple(all(outcomes[ident] for ident in ids) for outcomes in (first, second))
        counts[names[flags]] += 1
    counts["total"] = len(units)
    counts["delta_correct"] = counts["first_only"] - counts["second_only"]
    return counts


def report(cases, rows, exports):
    """Return JSON-ready metrics. The supervising runner verifies export hashes."""
    cases, rows = tuple(cases), tuple(rows)
    text = {name: contents.decode("utf-8") for name, contents in exports.items()}
    verified_cases = join(
        [(text["deduction-prompts.tsv"], text["deduction-keys.tsv"]),
         (text["recall-prompts.tsv"], text["recall-keys.tsv"])],
        text["recall/choices.tsv"],
    )
    if cases != verified_cases:
        raise ValueError("cases differ from the canonical development join")

    prepared = prepare_archives(cases)
    by_case = {case.id: case for case in cases}
    by_arm = {arm: {} for arm in ARMS}
    answers = {arm: {} for arm in ARMS}
    for row in rows:
        case = by_case.get(row.case_id)
        if (case is None or row.arm_id not in by_arm or row.family != case.family
                or row.case_id in by_arm[row.arm_id]):
            raise ValueError("unexpected or duplicate outcome cell")
        receipt = row.receipt
        complete = receipt.final_stop is FinalStop.COMPLETE
        if complete and receipt.answer not in case.choices:
            raise ValueError("invalid complete final")
        correct = complete and receipt.answer == case.expected
        if row.correct != correct:
            raise ValueError("outcome disagrees with independent score")
        by_arm[row.arm_id][row.case_id] = row
        answers[row.arm_id][row.case_id] = correct
    if any(grid.keys() != by_case.keys() for grid in by_arm.values()):
        raise ValueError("completed outcome grid is incomplete")

    depths = _depths(cases, text["proof-depths.tsv"])
    baseline = _logic_baselines(text["deduction/baselines.tsv"])
    units = defaultdict(list)
    case_metadata = {}
    for unit, family, capability, variant, depth in roster():
        ident = f"{unit}-{variant}"
        case_metadata[ident] = {"unit": unit, "family": family, "capability": capability,
                                "variant": variant, "designated_depth": int(depth)}
        if ident in depths:
            query, opposite = depths[ident]
            case_metadata[ident].update(query_depth=query, opposite_depth=opposite)
            units["cases/logic"].append((ident,))
            units[f"cases/logic/{variant}"].append((ident,))
            units[f"cases/designated-depth/{depth}"].append((ident,))
            units[f"cases/signed-depth/{query}/{opposite}"].append((ident,))
        for scope in (capability, family, f"{capability}/{variant}", f"{family}/{variant}"):
            units[f"cases/{scope}"].append((ident,))
    for family, name, ids in contrasts(prepared[0]):
        units[f"groups/{name}"].append(ids)
        units[f"groups/{family}/{name}"].append(ids)

    summaries = summarize(rows)
    arm_reports = {}
    for arm, grid in by_arm.items():
        groups = paired(cases, list(grid.values()), prepared)
        group_counts = {}
        for name, scores in groups.items():
            counts = dict(scores)
            members = units.get(f"groups/{name}")
            if members and len(members[0]) == 2:
                counts["both_complete"] = counts["total"] - counts["incomplete"]
            shortcuts = {rule.removeprefix("baseline/"): score for rule, score in counts.items()
                         if rule.startswith("baseline/")}
            if name in ("decisive", "irrelevant", "distractor"):
                shortcuts = {rule: score["correct"] for rule, score in baseline[f"{name}-pair"].items()}
            if shortcuts:
                counts["strongest_shortcut_correct"] = max(shortcuts.values())
                counts["shortcuts"] = shortcuts
            group_counts[name] = counts
        family_counts = {family: dict(counts) for (ident, family), counts in summaries.items()
                         if ident == arm}
        totals = Counter()
        for counts in family_counts.values():
            totals.update(counts)
        arm_reports[arm] = {
            "families": family_counts,
            "total": dict(totals),
            "scores": group_counts,
            "case_scores": {
                name[len("cases/"):]: {
                    "correct": sum(answers[arm][ids[0]] for ids in members),
                    "total": len(members),
                }
                for name, members in units.items() if name.startswith("cases/")
            },
            "case_correct": answers[arm],
        }

    archive_only_maxima = [
        max(Counter(by_case[ident].expected for ident in ids).values())
        for ids in prepared[0].values()
    ]
    return {
        "arms": arm_reports,
        "cases": case_metadata,
        "deduction_shortcuts": baseline,
        "archive_only": {
            "correct_max": sum(archive_only_maxima),
            "total": sum(map(len, prepared[0].values())),
            "query_pairs_correct_max": sum(maximum == 2 for maximum in archive_only_maxima),
            "query_pairs_total": len(archive_only_maxima),
        },
        "comparisons": {
            f"{first}-vs-{second}": {
                name: _cross_tab(members, answers[first], answers[second])
                for name, members in units.items()
            }
            for first, second in COMPARISONS
        },
    }
