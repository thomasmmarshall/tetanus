"""Read and independently check the frozen Study 002 development roster."""
from collections import Counter
from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import development
from harness import matched
from preflight.check import artifact_identity, CLOSURE_POLICY, QUANTIZATION

ROOT = Path(__file__).resolve().parent
ARM_SPECS = (
    ("instruct", "qwen3-4b", 0),
    ("thinking-128", "qwen3-4b-thinking-2507", 128),
    ("thinking-512", "qwen3-4b-thinking-2507", 512),
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))


def read_registration():
    config = json.loads((ROOT / "registration.json").read_bytes())
    ids = [spec[0] for spec in ARM_SPECS]
    controls = dict(
        schema_version=1, study="002", split="development",
        arms=[dict(id=i, model_id=m, reasoning_limit=n) for i, m, n in ARM_SPECS],
        settings=dict(context_limit=2048, batch_size=512, threads=4, metal=True,
                      final_limit=16, seed=20270101, sampler="greedy"),
        schedule=dict(case_order="development.roster", block_key="canonical_index_mod_6",
                      cases_per_block=18, arm_orders=list(itertools.permutations(ids))),
        limits=dict(run_seconds=14400, cell_seconds=120, positive_swap_abort=True),
        artifact_manifest=dict(path="candidates.lock", sha256=digest((ROOT / "candidates.lock").read_bytes())),
    )
    if canonical({k: v for k, v in config.items() if k != "roster"}) != canonical(controls):
        raise ValueError("registration or model manifest drift")
    return config


def export():
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        binary = work / "deduction"
        subprocess.run(["rustc", "--edition", "2024", "-D", "warnings",
                        ROOT / "deduction/study.rs", "-o", binary], check=True)
        data = {file: subprocess.check_output([binary, mode, "development"])
                for file, mode in (("deduction-prompts.tsv", "prompts"),
                                   ("deduction-keys.tsv", "keys"),
                                   ("proof-depths.tsv", "proof-depths"))}
        tasks, key = work / "recall-prompts.tsv", work / "recall-keys.tsv"
        subprocess.run([sys.executable, "-B", ROOT / "recall/fixtures.py", "dev", tasks, key],
                       check=True)
        for path in (tasks, key):
            data[path.name] = path.read_bytes()
        for file in ("recall/choices.tsv", "deduction/baselines.tsv"):
            data[file] = (ROOT / file).read_bytes()
    return data


@dataclass(frozen=True)
class Plan:
    cases: tuple
    arms: tuple
    settings: matched.Settings
    config: dict
    exports: dict

    def sweeps(self, preflight):
        if preflight:
            for checkpoint in (matched.Checkpoint.INSTRUCT_2507, matched.Checkpoint.THINKING_2507):
                yield checkpoint, [(arm, i) for arm in self.arms if arm.checkpoint == checkpoint
                                   for i in range(len(self.cases))]
        else:
            arms = {arm.id: arm for arm in self.arms}
            for block, order in enumerate(self.config["schedule"]["arm_orders"]):
                for name in order:
                    arm = arms[name]
                    yield arm.checkpoint, [(arm, i) for i in range(block, len(self.cases), 6)]

    def request(self, arm, index):
        case = self.cases[index]
        return matched.Request(arm, case.prompt, case.choices, self.settings.final_limit,
                               self.settings.context_limit, self.settings.seed + index)


def assemble(config, data):
    roster = config["roster"]
    if {k: digest(v) for k, v in data.items()} != roster["exports_sha256"]:
        raise ValueError("development export drift")
    cases = development.join([(data[k + "-prompts.tsv"].decode(), data[k + "-keys.tsv"].decode())
                              for k in ("deduction", "recall")], data["recall/choices.tsv"].decode())
    if (len(cases) != 108 or roster["case_count"] != len(cases)
            or dict(Counter(c.family for c in cases)) != roster["family_counts"]):
        raise ValueError("family roster changed")
    development.prepare_archives(cases)
    arms = []
    for name, _, limit in ARM_SPECS:
        cp = matched.Checkpoint.THINKING_2507 if limit else matched.Checkpoint.INSTRUCT_2507
        arms.append(matched.Arm(name, cp, artifact_identity(cp), QUANTIZATION, limit,
                                closure_policy=CLOSURE_POLICY if limit else None))
    controls = config["settings"]
    settings = matched.Settings(frozenset(roster["family_counts"]), controls["final_limit"],
                                controls["context_limit"], controls["seed"])
    matched._validate_plan(cases, tuple(arms), settings)
    return Plan(cases, tuple(arms), settings, config, data)
