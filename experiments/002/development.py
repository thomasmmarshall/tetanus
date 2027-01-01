"""Join the two public development generators to the backend-injected harness."""
from collections import Counter, defaultdict
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from recall.fixtures import archive_text, evidence_baselines
from harness.matched import Case, FinalStop, run_matched

ROOT = Path(__file__).resolve().parent
LOGIC = {
    "single-step": ("deduction", 1), "directed-chain": ("transitivity", 2),
    "shared-witness": ("variable-binding", 1), "branch-join": ("compositional-depth", 3),
    "local-conflict": ("contradiction", 2), "absent-premise": ("missing-information", 1),
}
FACTS = ("national-capital", "planet-position", "element-name")
EDITS = ("decisive", "irrelevant", "distractor")
RECALL = ("direct", "paraphrase")
RECOVERY = ("oracle", "distracted", "reordered", "replaced", "missing")


def roster():
    for family, (capability, depth) in LOGIC.items():
        for variant in ("original", *EDITS):
            yield family, family, capability, variant, str(depth)
    for family in FACTS:
        for index in range(1, 5):
            for variant in (*RECALL, *RECOVERY):
                capability = "factual-recall" if variant in RECALL else "evidence-recovery"
                yield f"dev-{family}-{index}", family, capability, variant, "0"


def table(text, header):
    lines = text.splitlines()
    if not lines or lines[0].split("\t") != header.split():
        raise ValueError("wrong TSV header")
    for line in lines[1:]:
        cells = line.split("\t")
        if len(cells) != len(header.split()) or not all(cells):
            raise ValueError("invalid TSV row")
        yield cells


def join(exports, vocabulary):
    choices = defaultdict(list)
    for capability, label in table(vocabulary, "capability label"):
        choices[capability].append(label)
    prompts, keys = {}, {}
    for public, private in exports:
        for ident, *values in table(public, "id family capability variant depth prompt"):
            if ident in prompts:
                raise ValueError("duplicate prompt ID")
            prompts[ident] = values
        for ident, label in table(private, "id label"):
            if ident in keys:
                raise ValueError("duplicate key ID")
            keys[ident] = label
    if set(choices) != {"factual-recall", "evidence-recovery"}:
        raise ValueError("wrong public choice groups")
    cases = []
    for unit, family, capability, variant, depth in roster():
        ident = f"{unit}-{variant}"
        row = prompts.pop(ident, None)
        if not row or row[:-1] != [family, capability, variant, depth]:
            raise ValueError("wrong development roster")
        allowed = ("YES", "NO", "BOTH", "UNKNOWN") if family in LOGIC else tuple(choices[capability])
        label = keys.pop(ident, None)
        if label not in allowed or len(set(allowed)) != len(allowed):
            raise ValueError("bad key or public choices")
        if not row[-1].strip():
            raise ValueError("empty prompt")
        cases.append(Case(ident, family, row[-1].replace(r"\n", "\n"), allowed, label))
    if keys or prompts or len({case.prompt for case in cases}) != len(cases):
        raise ValueError("extra rows or repeated prompts")
    by_id = {case.id: case for case in cases}
    for unit, family, _, variant, _ in roster():
        if variant in ("original", "direct", "oracle"):
            continue
        anchor = "original" if family in LOGIC else ("direct" if variant == "paraphrase" else "oracle")
        key = by_id[f"{unit}-{variant}"].expected
        changed = key != by_id[f"{unit}-{anchor}"].expected
        if changed != (variant in ("decisive", "replaced", "missing")):
            raise ValueError("unexpected contrast key")
        if variant == "missing" and key != "missing":
            raise ValueError("missing record must require abstention")
    return tuple(cases)


def development(binary):
    def logic(mode):
        return subprocess.check_output([binary, mode, "development"], text=True)

    with tempfile.TemporaryDirectory() as work:
        tasks, keys = (Path(work) / name for name in ("tasks.tsv", "keys.tsv"))
        subprocess.run([sys.executable, "-B", ROOT / "recall/fixtures.py", "dev", tasks, keys],
                       check=True)
        return join([(logic("prompts"), logic("keys")), (tasks.read_text(), keys.read_text())],
                    (ROOT / "recall/choices.tsv").read_text())


def prepare_archives(cases):
    """Resolve every public archive and query pair before spending a token."""
    by_id = {case.id: case for case in cases}
    archives = defaultdict(list)
    rules = {}
    for unit, family, capability, variant, _ in roster():
        if capability != "evidence-recovery":
            continue
        ident = f"{unit}-{variant}"
        case = by_id[ident]
        query = re.search(r"\n\nWhat label is recorded for the exact subject ([^?\n]+)\?", case.prompt)
        if not query or case.prompt.count("Archive:\n") != 1:
            raise ValueError("invalid archive prompt")
        text = archive_text(case.prompt)
        records = {}
        for line in text.splitlines():
            key, separator, value = line.partition(" = ")
            if (not separator or not key or key in records or value not in case.choices
                    or value == "missing"):
                raise ValueError("invalid archive row")
            records[key] = value
        if (len(records) != (1 if variant == "oracle" else 3)
                or records.get(query[1], "missing") != case.expected):
            raise ValueError("archive disagrees with reference")
        rules[ident] = evidence_baselines(case.prompt)
        if variant in ("distracted", "missing"):
            archives[family, text].append(ident)
    for ids in archives.values():
        if sorted(i.rsplit("-", 1)[1] for i in ids) != ["distracted", "missing"]:
            raise ValueError("unmatched archive")
    return archives, rules


def contrasts(archives):
    """Yield matched group membership in stable scorer order."""
    for (family, _), ids in archives.items():
        yield family, "query", tuple(ids)

    for unit, family, _, variant, _ in roster():
        if variant == "original":
            memberships = {edit: ("original", edit) for edit in EDITS}
        elif variant == "direct":
            memberships = {"recall": RECALL, "position": ("distracted", "reordered"),
                         "value": ("distracted", "replaced"), "missing": ("missing",),
                         "inline": ("oracle",)}
        else:
            continue
        for name, members in memberships.items():
            yield family, name, tuple(f"{unit}-{member}" for member in members)


def paired(cases, rows, prepared=None):
    """Count all-correct units and answer changes separately within each arm."""
    by_id = {case.id: case for case in cases}
    if (len(rows) != len(by_id) or {row.case_id for row in rows} != by_id.keys()
            or len({row.arm_id for row in rows}) != 1):
        raise ValueError("expected one complete arm")
    groups = defaultdict(Counter)
    answers = {}
    for row in rows:
        case = by_id[row.case_id]
        if row.family != case.family:
            raise ValueError("mismatched family")
        answers[row.case_id] = (row.receipt.answer if row.receipt.final_stop is FinalStop.COMPLETE
                                else None)
    baselines = {}
    archives, rules = prepare_archives(cases) if prepared is None else prepared

    def contrast(family, name, ids):
        labels = [answers[i] for i in ids]
        correct = all(answers[i] == by_id[i].expected for i in ids)
        for group in (name, family + "/" + name):
            counts = groups[group]
            counts.update(total=1, correct=int(correct), incomplete=int(None in labels))
            if ids[0] in baselines:
                for rule in baselines[ids[0]]:
                    counts["baseline/" + rule] += int(all(
                        baselines[i][rule] == by_id[i].expected for i in ids))
            if len(ids) == 2:
                counts["changed"] += int(None not in labels and labels[0] != labels[1])

    for unit, family, capability, variant, _ in roster():
        ident = f"{unit}-{variant}"
        key = by_id[ident].expected
        if capability == "evidence-recovery":
            baselines[ident] = dict(rules[ident], recall_reuse=answers[unit + "-direct"] or "")
        for scope in (capability, family + "/" + capability):
            counts = groups[scope + "/" + variant]
            counts.update(total=1, correct=int(answers[ident] == key))
            for rule, label in baselines.get(ident, {}).items():
                counts["baseline/" + rule] += int(label == key)

    for family, name, ids in contrasts(archives):
        contrast(family, name, ids)
    return dict(groups)


def evaluate(binary, arms, settings, backend):
    cases = development(binary)
    prepared = prepare_archives(cases)
    arms = tuple(arms)
    rows = run_matched(cases, arms, settings, backend)
    return rows, {arm.id: paired(cases, [row for row in rows if row.arm_id == arm.id], prepared)
                  for arm in arms}
