"""Run the frozen E00 schedule during a separately authorized physical Mac slot."""

import argparse
import io
import json
import os
import platform
import re
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from itertools import groupby
from pathlib import Path

import calibrate
from collect import ArmValidator, collect, replay
from adapter import KNOWN_BUILDS


ROOT = Path(__file__).resolve().parents[3]
ADAPTER = Path(__file__).resolve().parents[1] / "e01" / "adapter.py"


def command_output(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def provenance(model):
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ValueError("E00 requires the registered physical Apple Silicon Mac")
    if command_output("git", "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("tracked checkout changes prevent commit attribution")
    hardware = command_output("sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize")
    power = command_output("pmset", "-g", "batt")
    if hardware.splitlines() != ["Apple M2", str(8 * 2**30)] or "Now drawing from 'AC Power'" not in power:
        raise ValueError("E00 requires the registered 8 GiB M2 on AC power")
    manifest = replay.read_json(replay.MANIFEST)
    return {
        "commit": command_output("git", "rev-parse", "HEAD"),
        "hardware": hardware,
        "os": platform.platform(),
        "python": sys.version,
        "power_settings": command_output("pmset", "-g"),
        "power_source": power,
        "model_path": str(model),
        "model": manifest["model"],
        "llama_cpp": manifest["llama_cpp"],
        "workloads": replay.summary(replay.expected(manifest)),
        "schedule_seed": 17,
        "bootstrap_seed": 23,
    }


@contextmanager
def termination_guard():
    requested = False

    def request_stop(signum, frame):
        nonlocal requested
        # Do not raise during Popen: the supervisor must first obtain the child PID.
        requested = True

    def check_stop():
        if requested:
            raise InterruptedError("SIGTERM received")

    previous = signal.signal(signal.SIGTERM, request_stop)
    try:
        yield check_stop
    finally:
        signal.signal(signal.SIGTERM, previous)


def launch(argv, log, check_stop):
    deadline = time.monotonic() + 3700
    check_stop()
    with log.open("x") as output, subprocess.Popen(
        argv, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, start_new_session=True
    ) as child:
        try:
            while True:
                check_stop()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(argv, 3700)
                try:
                    status = child.wait(timeout=min(remaining, 0.25))
                except subprocess.TimeoutExpired:
                    continue
                check_stop()
                return status
        except (KeyboardInterrupt, OSError, subprocess.TimeoutExpired):
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
            raise


def validate_provenance(folder, manifest):
    record = replay.read_json(folder / "provenance.json")
    if not isinstance(record, dict):
        raise ValueError("arm provenance must be an object")
    model = manifest["model"]
    pinned = manifest["llama_cpp"]
    build = record.get("build")
    revision = record.get("revision")
    source = record.get("source_revision")
    if (type(record.get("model_bytes")) is not int or record["model_bytes"] != model["bytes"]
            or record.get("model_sha256") != model["sha256"]):
        raise ValueError("arm provenance model mismatch")
    if (type(build) is not int or (build, revision) != (pinned["build"], pinned["revision"])
            or not isinstance(source, str) or KNOWN_BUILDS.get(source) != (build, revision)):
        raise ValueError("arm provenance build or source mismatch")
    digest = record.get("adapter_sha256")
    clang = record.get("clang")
    argv = record.get("argv")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("arm provenance invalid adapter digest")
    if not isinstance(clang, str) or not clang.strip():
        raise ValueError("arm provenance missing compiler identity")
    if (not isinstance(argv, list) or not all(isinstance(arg, str) and arg for arg in argv)
            or argv[:7] != ["clang", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I"]
            or argv[8:12] != ["-fobjc-arc", "-framework", "Foundation", str(ADAPTER.with_suffix(".m"))]
            or argv[-2:-1] != ["-o"] or not Path(argv[-1]).is_absolute()
            or not Path(argv[-3]).is_absolute() or Path(argv[-3]).name != "libllama.dylib"):
        raise ValueError("arm provenance invalid compiler argv")
    return {"compiler_argv": argv[:-1], "clang": clang, "source_revision": source}


def run_series(root, model, metadata, runner=None):
    with termination_guard() as check_stop:
        return run_arms(root, model, metadata, runner, check_stop)


def run_arms(root, model, metadata, runner, check_stop):
    manifest = replay.read_json(replay.MANIFEST)
    root.mkdir(mode=0o700)
    (root / "provenance.json").write_text(replay.canonical(metadata) + "\n", encoding="utf-8")
    validator = ArmValidator()
    first_build = None
    with (root / "arms.jsonl").open("x", buffering=1, encoding="utf-8") as progress:
        for arm, requests in groupby(calibrate.schedule(), lambda key: key[:3]):
            name = "-".join(arm)
            folder = root / name
            argv = [sys.executable, "-B", str(ADAPTER), str(folder), "--model", str(model),
                    "--workload", arm[0], "--requests", "6"]
            print(replay.canonical(dict(arm=name, state="started", argv=argv)), file=progress)
            try:
                check_stop()
                log = root / f"{name}.launcher.log"
                status = launch(argv, log, check_stop) if runner is None else runner(argv, log)
                check_stop()
                if status:
                    raise ValueError(f"adapter exited {status}")
                build = validate_provenance(folder, manifest)
                if first_build is not None:
                    replay.require_match(first_build, build, f"{name}: compiler provenance changed")
                rows = validator.validate(folder, requests)
                check_stop()
                if first_build is None:
                    first_build = build
            except (KeyboardInterrupt, OSError, ValueError, subprocess.SubprocessError) as error:
                print(replay.canonical(dict(arm=name, state="failed",
                                            error=str(error) or type(error).__name__)), file=progress)
                raise
            flags = [dict(request=int(key), swap_pages=after - before, pressure=pressure)
                     for _, _, _, key, _, before, after, pressure, _ in rows
                     if after > before or pressure == "elevated"]
            print(replay.canonical(dict(arm=name, state="validated", flags=flags)), file=progress)
        check_stop()
        payload = collect(root)
        check_stop()
        decision = calibrate.analyze(io.StringIO(payload))
        (root / "calibration.csv").write_text(payload, encoding="utf-8")
        (root / "calibration.json").write_text(replay.canonical(decision) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new local run directory")
    parser.add_argument("--model", required=True, type=Path)
    args = parser.parse_args()
    try:
        model = args.model.resolve(strict=True)
        run_series(args.directory.resolve(), model, provenance(model))
    except (KeyboardInterrupt, OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error or type(error).__name__}\n")


if __name__ == "__main__":
    main()
