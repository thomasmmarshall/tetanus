"""Run the frozen E00 schedule during a separately authorized physical Mac slot."""

import argparse
import io
import json
import os
import platform
import signal
import subprocess
import sys
from itertools import groupby
from pathlib import Path

import calibrate
from collect import ArmValidator, collect, replay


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


def launch(argv, log):
    with log.open("x") as output, subprocess.Popen(
        argv, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, start_new_session=True
    ) as child:
        try:
            return child.wait(timeout=3700)
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
            raise


def run_series(root, model, metadata, runner=launch):
    root.mkdir(mode=0o700)
    (root / "provenance.json").write_text(replay.canonical(metadata) + "\n", encoding="utf-8")
    validator = ArmValidator()
    with (root / "arms.jsonl").open("x", buffering=1, encoding="utf-8") as progress:
        for arm, requests in groupby(calibrate.schedule(), lambda key: key[:3]):
            name = "-".join(arm)
            folder = root / name
            argv = [sys.executable, "-B", str(ADAPTER), str(folder), "--model", str(model),
                    "--workload", arm[0], "--requests", "6"]
            print(replay.canonical(dict(arm=name, state="started", argv=argv)), file=progress)
            try:
                status = runner(argv, root / f"{name}.launcher.log")
                if status:
                    raise ValueError(f"adapter exited {status}")
                rows = validator.validate(folder, requests)
            except (KeyboardInterrupt, OSError, ValueError, subprocess.SubprocessError) as error:
                print(replay.canonical(dict(arm=name, state="failed",
                                            error=str(error) or type(error).__name__)), file=progress)
                raise
            flags = [dict(request=int(key), swap_pages=after - before, pressure=pressure)
                     for _, _, _, key, _, before, after, pressure, _ in rows
                     if after > before or pressure == "elevated"]
            print(replay.canonical(dict(arm=name, state="validated", flags=flags)), file=progress)
        payload = collect(root)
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
