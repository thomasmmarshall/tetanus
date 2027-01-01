#!/usr/bin/env python3
"""Generate offline recall and recovery prompts and independent answer keys."""

import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

# Each family contains the subject and answer-bearing fact for two fixed paraphrases.
FAMILIES = {
    "calibration": {
        "animal-young": (
            "What is a young {subject} called?",
            "Give the usual name for a baby {subject}.",
            (("goat", "kid"), ("sheep", "lamb"), ("deer", "fawn"), ("cow", "calf")),
        ),
    },
    "dev": {
        "national-capital": (
            "What is the capital of {subject}?",
            "Name the capital city of {subject}.",
            (("France", "paris"), ("Japan", "tokyo"), ("Italy", "rome"), ("Kenya", "nairobi")),
        ),
        "planet-position": (
            "What is {subject}'s ordinal position from the Sun?",
            "Counting planets outward from the Sun, which ordinal describes {subject}?",
            (("Mercury", "first"), ("Venus", "second"), ("Earth", "third"), ("Mars", "fourth")),
        ),
        "element-name": (
            "Which chemical element has the symbol {subject}?",
            "Give the element name corresponding to the chemical symbol {subject}.",
            (("Au", "gold"), ("Fe", "iron"), ("Ag", "silver"), ("Cu", "copper")),
        ),
    },
}
WORD_FORMAT = "Reply with one lowercase ASCII word only."
ARCHIVE_LABELS = {
    "animal-young": ("velot", "sadun", "morak", "fitel", "gared", "norem", "hezif", "luban"),
    "national-capital": ("zavik", "nerum", "pavol", "tesim", "ranel", "lolut", "hemar", "bavik"),
    "planet-position": ("vasit", "pilum", "detar", "gofel", "emruk", "fonar", "uvrel", "zuket"),
    "element-name": ("kirav", "welot", "besul", "osfan", "palek", "docan", "samit", "vezut"),
}


@dataclass(frozen=True)
class Fixture:
    id: str
    family: str
    capability: str
    variant: str
    prompt: str
    label: str


def archive_prompt(subject, rows):
    records = "\n".join(f"{key} = {value}" for key, value in rows)
    return (
        "Use this invented archive. Each row maps an exact subject to its label.\n"
        f"Archive:\n{records}\n\n"
        f"What label is recorded for the exact subject {subject}? "
        f"If there is no exact match, reply missing. {WORD_FORMAT}"
    )


def fixtures(split):
    for family_index, (family, (direct, paraphrase, facts)) in enumerate(FAMILIES[split].items()):
        labels = ARCHIVE_LABELS[family]
        archives = []
        for index in range(len(facts)):
            absent_index = (index + 1) % len(facts)
            peers = [(peer, labels[j]) for j, (peer, _) in enumerate(facts)
                     if j not in (index, absent_index)]
            position = (family_index + index) % (len(peers) + 1)
            peers.insert(position, (facts[index][0], labels[index]))
            archives.append(peers)
        for index, (subject, known) in enumerate(facts):
            stem = f"{split}-{family}-{index + 1}"
            for variant, question in (("direct", direct), ("paraphrase", paraphrase)):
                yield Fixture(
                    f"{stem}-{variant}", family, "factual-recall", variant,
                    f"{question.format(subject=subject)} {WORD_FORMAT}", known,
                )

            value = labels[index]
            replacement = labels[index + len(facts)]
            rows = archives[index]
            replaced = [(key, replacement if key == subject else label) for key, label in rows]
            missing = archives[index - 1]
            arms = (
                ("oracle", [(subject, value)], value),
                ("distracted", rows, value),
                ("reordered", rows[1:] + rows[:1], value),
                ("replaced", replaced, replacement),
                ("missing", missing, "missing"),
            )
            for variant, archive, expected in arms:
                yield Fixture(
                    f"{stem}-{variant}", family, "evidence-recovery", variant,
                    archive_prompt(subject, archive), expected,
                )


def archive_text(prompt):
    return prompt.split("Archive:\n", 1)[1].split("\n\n", 1)[0]


def evidence_baselines(prompt, closed_book_answer=""):
    """Read the public archive only. Reuse can also take an actual recall response."""
    rows = archive_text(prompt).splitlines()
    values = [row.split(" = ", 1)[1] for row in rows]
    return {
        "first": values[0],
        "last": values[-1],
        "frequency": Counter(values).most_common(1)[0][0],
        "query_blind_key_order": min(rows).split(" = ", 1)[1],
        "always_missing": "missing",
        "recall_reuse": closed_book_answer.strip(" \t\r\n\v\f"),
    }


def write(split, task_path, key_path):
    if task_path.resolve() == key_path.resolve():
        raise ValueError("task and key paths must be different")
    if task_path.exists() and key_path.exists() and task_path.samefile(key_path):
        raise ValueError("task and key paths must be different")
    with task_path.open("w", encoding="utf-8", newline="") as tasks:
        with key_path.open("w", encoding="utf-8", newline="") as key:
            public = csv.writer(tasks, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_NONE)
            private = csv.writer(key, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_NONE)
            public.writerow(("id", "family", "capability", "variant", "depth", "prompt"))
            private.writerow(("id", "label"))
            for row in fixtures(split):
                public.writerow((
                    row.id, row.family, row.capability, row.variant, 0,
                    row.prompt.replace("\n", r"\n"),
                ))
                private.writerow((row.id, row.label))


def show_baselines(split):
    counts = Counter()
    totals = Counter()
    recall = {}
    groups = {
        "position_pair": ("distracted", "reordered"),
        "value_flip_pair": ("distracted", "replaced"),
    }
    outcomes = {}
    archive_answers = {}
    for row in fixtures(split):
        subject_id = row.id.rsplit("-", 1)[0]
        if row.variant == "direct":
            recall[subject_id] = row.label
        if row.capability == "evidence-recovery":
            if row.variant in ("distracted", "missing"):
                archive_answers.setdefault(archive_text(row.prompt), Counter())[row.label] += 1
            # A perfect closed-book response is a diagnostic for memory reliance.
            predictions = evidence_baselines(row.prompt, recall[subject_id])
            outcomes.setdefault(subject_id, {})[row.variant] = {
                baseline: answer == row.label for baseline, answer in predictions.items()
            }

    for variants in outcomes.values():
        for name, members in groups.items():
            for baseline in variants[members[0]]:
                key = (name, baseline)
                counts[key] += all(variants[arm][baseline] for arm in members)
                totals[key] += 1
        for arm, baselines in variants.items():
            for baseline, passed in baselines.items():
                key = (arm, baseline)
                counts[key] += passed
                totals[key] += 1

    # Optimistic ceiling for any deterministic prediction given only the archive rows.
    ceiling = ("same_archive", "query_blind_ceiling")
    counts[ceiling] = sum(max(labels.values()) for labels in archive_answers.values())
    totals[ceiling] = sum(sum(labels.values()) for labels in archive_answers.values())
    print("group\tbaseline\tcorrect\ttotal")
    for group, baseline in sorted(totals):
        key = (group, baseline)
        print(f"{group}\t{baseline}\t{counts[key]}\t{totals[key]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=FAMILIES)
    parser.add_argument("tasks", type=Path, nargs="?")
    parser.add_argument("key", type=Path, nargs="?")
    parser.add_argument("--baselines", action="store_true")
    args = parser.parse_args()
    if args.baselines and args.tasks is None and args.key is None:
        show_baselines(args.split)
    elif not args.baselines and args.tasks is not None and args.key is not None:
        write(args.split, args.tasks, args.key)
    else:
        parser.error("provide task and key paths or --baselines")


if __name__ == "__main__":
    main()
