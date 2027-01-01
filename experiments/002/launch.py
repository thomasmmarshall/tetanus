"""Explicitly released physical Mac runs only. Preflight never invokes decode."""
import argparse
from enum import Enum
import json
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys

from plan import ROOT, assemble, canonical, digest, export, read_registration
from live.native import compile_shim
from outcomes import report
from supervisor import execute, key, validate_token


PROTOCOL = "single-output-v1"


def command(*args):
    return subprocess.check_output(args, text=True, timeout=20).strip()


def dependencies():
    libraries = {}
    for package in ("llama", "ggml"):
        root = Path(command("pkg-config", "--variable=libdir", package))
        main = root / f"lib{package}.dylib"
        for item in {main, *root.glob(f"lib{package}-*.dylib")}:
            path = item.resolve(strict=True)
            if str(path) not in libraries:
                libraries[str(path)] = digest(path.read_bytes())
    return libraries


def metadata(sha, plan):
    if command("git", "rev-parse", "HEAD") != sha or command("git", "status", "--porcelain"):
        raise ValueError("expected clean released checkout")
    if (ROOT.parents[1] != Path.cwd() or platform.system() != "Darwin"
            or command("sysctl", "-n", "machdep.cpu.brand_string") != "Apple M2"
            or int(command("sysctl", "-n", "hw.memsize")) != 8 * 2**30):
        raise ValueError("require the registered M2 8 GiB host and checkout root")
    return dict(sha=sha, protocol=PROTOCOL, requested_outputs=1,
                requested_outputs_per_sequence=1, dependencies=dependencies(),
                registration=digest(canonical(plan.config).encode()),
                hardware=command("sysctl", "-n", "hw.model"),
                gpu=json.loads(command("system_profiler", "SPDisplaysDataType", "-json"))[
                    "SPDisplaysDataType"][0]["sppci_model"],
                memory_bytes=8 * 2**30, os=command("sw_vers"), python=sys.version,
                rust=command("rustc", "-V"), compiler=command("clang", "--version"),
                build_flags="-std=c11 -O2 -Wall -Wextra -Werror -dynamiclib",
                link_flags=command("pkg-config", "--cflags", "--libs", "llama", "ggml"),
                artifacts={a.id: a.artifact_id for a in plan.arms})


def load_approval(directory, expected, provenance, plan):
    path = directory / "approval.json"
    if directory.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError("untrusted preflight path")
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError("unapproved preflight file")
    approval = json.loads(raw)
    library = directory / "shim.dylib"
    if (library.is_symlink() or not library.is_file()
            or digest(library.read_bytes()) != approval["library"]
            or approval["provenance"] != provenance):
        raise ValueError("preflight runtime drift")
    proofs = approval["proofs"]
    if len(proofs) != len(plan.arms) * len(plan.cases):
        raise ValueError("wrong preflight count")
    for arm in plan.arms:
        for i, case in enumerate(plan.cases):
            validate_token(arm, plan.request(arm, i), proofs[key(arm, case)])
    return library, proofs


def encode(value):
    if isinstance(value, Enum):
        return value.value
    raise TypeError(type(value).__name__)


def run(args, directory):
    if ROOT.parents[1] != Path.cwd() or command("git", "rev-parse", "HEAD") != args.released_commit:
        raise ValueError("expected released root")
    if command("git", "status", "--porcelain"):
        raise ValueError("checkout is dirty")
    plan = assemble(read_registration(), export())
    provenance = metadata(args.released_commit, plan)
    with (directory / "events.jsonl").open("x") as stream:
        def emit(event):
            print(json.dumps(event, default=encode, allow_nan=False), file=stream, flush=True)

        emit(dict(event="launch", argv=sys.argv, provenance=provenance))
        try:
            previous = directory.parent / ("002-preflight-" + args.released_commit)
            if args.phase == "preflight":
                library = compile_shim(directory / "shim.dylib")
                proofs = None
            else:
                library, proofs = load_approval(previous, args.preflight_sha256, provenance, plan)
            binary = digest(library.read_bytes())
            emit(dict(event="runtime", library=binary))
            result = execute(plan, args.models, library, emit, approved=proofs)
            if args.phase == "preflight":
                record = dict(provenance=provenance, library=binary, proofs=result)
                (directory / "approval.json").write_text(canonical(record) + "\n")
            else:
                summary = report(plan.cases, result, plan.exports)
                (directory / "outcomes.json").write_text(canonical(summary) + "\n")
        except BaseException as exc:
            emit(dict(event="aborted", error=type(exc).__name__))
            raise



def stop(*_):
    raise InterruptedError("supervisor terminated")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "run"))
    parser.add_argument("--protocol", required=True, choices=(PROTOCOL,))
    parser.add_argument("--released-commit", required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--mac-slot-granted", action="store_true", required=True)
    parser.add_argument("--preflight-sha256")
    args = parser.parse_args()
    if not re.fullmatch("[a-f0-9]{40}", args.released_commit):
        parser.error("expected an exact approved commit")
    if args.phase == "run":
        if not re.fullmatch("[a-f0-9]{64}", args.preflight_sha256 or ""):
            parser.error("expected a separately approved preflight digest")
    elif args.preflight_sha256 is not None:
        parser.error("no previous receipt expected during preflight")
    if not args.models.is_absolute() or args.models.is_symlink() or not args.models.is_dir():
        parser.error("use an absolute trusted model directory")
    signal.signal(signal.SIGTERM, stop)
    os.umask(0o077)
    directory = Path("runs") / f"002-{args.phase}-{args.released_commit}"
    if directory.parent.is_symlink():
        parser.error("runs must be a local directory")
    directory.mkdir(parents=True, exist_ok=False)
    with (directory / "process.log").open("x") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        run(args, directory.absolute())


if __name__ == "__main__":
    main()
