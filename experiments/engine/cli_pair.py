"""One prospective physical CLI comparison. Requires coordinator dispatch."""
import argparse
import json
import math
import os
from pathlib import Path
import platform
import secrets
from statistics import median
import subprocess
import sys
import time

from host_probe import HostProbe, SECOND
from replay_host import require, unique_object
from swap_monitor import Monitor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/qwen3-reference"))
from first_token import file_sha256, launch, pin, termination_guard

PAIRS = 12
ARGS = ["--tokens", ",".join(map(str, range(16))), "--generate", "16",
        "--repeat", "1", "--warmup", "1", "--context", "1024",
        "--forced", ",".join(map(str, range(42, 57)))]


def trials(raw):
    lines = raw.splitlines()
    require(len(lines) == 2 and raw.endswith(b"\n"), "expected two flushed trials")
    warm, measured = [json.loads(line, object_pairs_hook=unique_object) for line in lines]
    for row, flag in ((warm, True), (measured, False)):
        require(type(row) is dict and set(row) == {"warmup", "tokens", "prefill_ns", "decode_ns"}
                and row["warmup"] is flag, "trial schema or order")
        require(all(type(row[key]) is int and 0 < row[key] < 60 * SECOND
                    for key in ("prefill_ns", "decode_ns")), "invalid duration")
        ids = row["tokens"]
        require(type(ids) is list and len(ids) == 16 and
                all(type(x) is int and 0 <= x < 151936 for x in ids), "invalid predictions")
    require(warm["tokens"] == measured["tokens"], "unstable winners after reset")
    return measured


def total(row):
    return row["prefill_ns"] + row["decode_ns"]


def analyze(blocks):
    require(len(blocks) == PAIRS and all(set(b) == {"llama", "tetanus"} for b in blocks),
            "incomplete pairs")
    paired = [(b["llama"], b["tetanus"]) for b in blocks]
    ratios = sorted(total(a) / total(b) for a, b in paired)
    wins = sum(total(a) > total(b) for a, b in paired)
    losses = sum(total(a) < total(b) for a, b in paired)
    n = wins + losses
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1))
    speeds = {name: dict(
        prompt_tps=median(16 * SECOND / b[name]["prefill_ns"] for b in blocks),
        decode_tps=median(15 * SECOND / b[name]["decode_ns"] for b in blocks))
        for name in ("tetanus", "llama")}
    return dict(speeds=speeds, median_ratio=median(ratios), interval=[ratios[2], ratios[9]],
                wins=wins, losses=losses, ties=PAIRS-n, p=min(1, 2 * tail / 2**n),
                first_matches=sum(a["tokens"][0] == b["tokens"][0] for a, b in paired),
                matches=sum(x == y for a, b in paired for x, y in zip(a["tokens"], b["tokens"])),
                prefill_ratio=median(a["prefill_ns"]/b["prefill_ns"] for a, b in paired),
                decode_ratio=median(a["decode_ns"]/b["decode_ns"] for a, b in paired))


def save(path, record):
    with path.open("x") as stream:
        print(json.dumps(record), file=stream)


def arm(command, prefix, probe, stop):
    probe.sample()
    before = probe.swap_bytes
    with prefix.with_suffix(".jsonl").open("xb") as out, prefix.with_suffix(".err").open("xb") as err:
        launch(command + ARGS, 60, stop, poll_worker=lambda pid: probe.poll(),
               stdout=out, stderr=err, stdin=subprocess.DEVNULL)
    probe.sample()
    row = trials(prefix.with_suffix(".jsonl").read_bytes())
    row["swap_bytes"] = probe.swap_bytes - before
    return row


def run(directory, commands, model, probe, stop, order):
    blocks = []
    identity = model.stat()
    require(identity.st_size == pin()["bytes"], "wrong model size")
    with (directory / "digest").open("xb") as output:
        launch(["/usr/bin/shasum", "-a", "256", str(model)], 60, stop,
               poll_worker=lambda pid: probe.poll(), stdout=output)
    require((directory / "digest").read_text().split()[0] == pin()["sha256"], "model digest")
    for i, first in enumerate(order):
        block = {}
        for name in (first, "llama" if first == "tetanus" else "tetanus"):
            stop()
            current = model.stat()
            require(os.path.samestat(current, identity) and current.st_ctime_ns == identity.st_ctime_ns,
                    "model changed")
            block[name] = arm(commands[name], directory / f"{i:02}-{name}", probe, stop)
        save(directory / f"{i:02}-pair.json", block)
        blocks.append(block)
    return blocks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("llama", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tetanus", type=Path, default=ROOT / "target/release/tetanus")
    args = parser.parse_args()
    directory = args.directory
    require(platform.system() == "Darwin" and platform.machine() == "arm64", "physical Mac only")
    power = subprocess.check_output(["/usr/bin/pmset", "-g", "batt"], timeout=5)
    require(b"AC Power" in power.splitlines()[0], "AC required")
    model = Path(os.environ["TETANUS_MODELS_DIR"]).resolve() / "qwen3-1.7b.gguf"
    commands = dict(tetanus=[str(args.tetanus.resolve()), "replay"],
                    llama=[str(args.llama.resolve()), str(model)])
    directory.mkdir(mode=0o700)
    order = [secrets.choice(("llama", "tetanus")) for _ in range(PAIRS)]
    deadline = time.monotonic_ns() + 1200 * SECOND
    save(directory / "plan.json", dict(order=order, model=pin(), policy="v2", deadline_ns=deadline,
         args=ARGS, platform=platform.platform(), power=power.decode(),
         head=subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True, timeout=5).strip(),
         binaries={key: file_sha256(Path(cmd[0])) for key, cmd in commands.items()}))
    probe = HostProbe(directory / "host", Monitor("performance", deadline, policy="v2"))
    with termination_guard() as stop:
        try:
            probe.start()
            blocks = run(directory, commands, model, probe, stop, order)
        finally:
            probe.finish()
        stop()
    final_power = subprocess.check_output(["/usr/bin/pmset", "-g", "batt"], timeout=5)
    require(b"AC Power" in final_power.splitlines()[0], "lost AC")
    result = dict(analyze(blocks), final_power=final_power.decode(), swap_bytes=probe.swap_bytes, flagged=probe.flagged)
    save(directory / "result.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
