"""Run the preregistered citation schedule only after release and a Mac grant."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import citation
import citation_adapter
import citation_report
import citation_telemetry as telemetry
from diagnostics import ANSWER_GRAMMAR, MODEL
import pilot


def output(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()


def preflight(commit):
    if output("git", "rev-parse", "HEAD") != commit or output("git", "status", "--porcelain"):
        raise ValueError("require a clean checkout at the released SHA")
    chip = output("sysctl", "-n", "machdep.cpu.brand_string")
    memory = int(output("sysctl", "-n", "hw.memsize"))
    if platform.system() != "Darwin" or chip != "Apple M2" or memory != 8 * 2**30:
        raise ValueError("expected the registered 8 GB M2")
    if os.getenv("RUSTFLAGS") or os.getenv("CARGO_ENCODED_RUSTFLAGS"):
        raise ValueError("use the registered default Rust build flags")
    subprocess.run(["cargo", "build", "--locked", "--bin", "tetanus"], check=True)
    return dict(runner_commit=commit, hardware=f"{chip}, {memory} bytes",
                os_version=output("sw_vers"), python_version=sys.version,
                backend_version=output("llama-server", "--version"),
                build_flags="cargo build --locked --bin tetanus, " + output("rustc", "-V"))


def write(stream, value):
    print(json.dumps(value, allow_nan=False), file=stream, flush=True)


def collect(directory, provenance):
    jobs = citation.schedule()
    if len(jobs) != telemetry.SETTINGS["episodes"] or MODEL != telemetry.MODEL_ENTRY[0]:
        raise ValueError("unexpected model or schedule size")
    with (directory / "events.jsonl").open("x") as events, (directory / "rows.jsonl").open("x") as rows:
        def emit(event):
            write(events, event)

        settings = dict(context=pilot.CONTEXT, slots=pilot.SLOTS, temperature=pilot.TEMPERATURE,
                        seed=pilot.SEED, max_tokens=pilot.MAX_TOKENS, max_calls=pilot.MAX_CALLS,
                        deadline_seconds=citation_adapter.DEADLINE_SECONDS, thinking=pilot.THINKING,
                        cache_ram=pilot.CACHE_RAM, schedule_seed=citation.SCHEDULE_SEED,
                        episodes=len(jobs))
        telemetry.record_provenance(emit, settings=settings, **provenance)
        with telemetry.process_swap(emit):
            with pilot.server(MODEL, verified=telemetry.verify_manifest(emit)) as server:
                engine = pilot.Llama(server.port, server.key, ANSWER_GRAMMAR)
                for job in jobs:
                    row = asdict(job)
                    with telemetry.episode_swap(row, emit):
                        row.update(citation_adapter.run_episode(engine, job))
                    citation_report.validate(row, job)
                    write(rows, row)
    with (directory / "rows.jsonl").open() as source:
        report = citation_report.report([json.loads(line) for line in source])
    with (directory / "report.json").open("x") as sink:
        write(sink, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--released-commit", required=True)
    parser.add_argument("--mac-slot-granted", action="store_true", required=True)
    args = parser.parse_args()
    if len(args.released_commit) != 40 or any(c not in "0123456789abcdef" for c in args.released_commit):
        parser.error("expected a full lowercase commit SHA")
    os.umask(0o077)
    directory = Path("runs") / ("citation-" + args.released_commit)
    directory.mkdir(parents=True, exist_ok=False)
    with (directory / "process.log").open("x") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        collect(directory, preflight(args.released_commit))


if __name__ == "__main__":
    main()
