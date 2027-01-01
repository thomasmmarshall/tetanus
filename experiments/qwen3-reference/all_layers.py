"""Release-gated single-token Metal capture against archived CPU and F64 controls."""
import argparse
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

import first_token
import layer_compare


TEST = "inspect::joined_zero::pinned_all_layers"


def clean_commit(root):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if (not re.fullmatch("[0-9a-f]{40}", commit)
            or subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"],
                                       cwd=root, text=True)):
        raise ValueError("observation requires a clean checkout at a known commit")
    return commit


def capture(description, test, env_prefix, comparator, case, *, require_cpu,
            build_timeout=None, worker_timeout=None, observer=None, frozen_receipt=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--released", action="store_true", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    if require_cpu:
        parser.add_argument("--cpu", required=True, type=Path)
    if frozen_receipt:
        parser.add_argument("--receipt", required=True, type=Path)
        parser.add_argument("--receipt-sha256", required=True)
    else:
        parser.add_argument("--reference", required=True, type=Path)
        parser.add_argument("--reference-verification", required=True, type=Path)
    args = parser.parse_args()
    if sys.platform != "darwin" or platform.machine() != "arm64":
        parser.error("requires a physical Apple Silicon Mac")
    root = first_token.ROOT
    output = args.output_dir.resolve()
    runs = root / "runs"
    if not output.is_relative_to(runs) or output == runs:
        parser.error("output must be a new directory beneath this checkout's ignored runs/")
    try:
        # Verify the archived controls before building. Keep the same parsed
        # rows for comparison after worker completion.
        initial = clean_commit(root) if observer is not None else None
        paths = ([args.receipt, args.receipt_sha256] if frozen_receipt
                 else [args.reference, args.reference_verification])
        if require_cpu:
            paths.insert(0, args.cpu)
        archives = comparator.load_archives(*paths)
        output.mkdir(parents=True)
        build, binary, digest = first_token.executable(output, timeout=build_timeout)
        command = [str(binary), "--exact", test, "--ignored"]
        provenance = {
            "model": archives.model, "hashes": archives.hashes,
            **case, "reference_precision": "f64",
            "metal_precision": comparator.PRECISION,
            "warmups": 0, "build_command": build, "command": command,
            "build_timeout_seconds": build_timeout,
            "worker_timeout_seconds": worker_timeout,
            "binary_sha256": digest, "host": platform.platform(),
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
            "working_tree": subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True),
        }
        (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
        metal = output / "metal.json"
        env = {**os.environ, f"{env_prefix}_RELEASE": "1", f"{env_prefix}_TRACE": str(metal)}
        if frozen_receipt:
            env[f"{env_prefix}_EXPECTED"] = ",".join(map(str, archives.expected))
        if observer is None:
            first_token.observed_run(command, output, env, timeout=worker_timeout)
        else:
            if provenance["working_tree"] or provenance["commit"] != initial or clean_commit(root) != initial:
                raise ValueError("observation checkout changed during build")
            observer(command, output, env, provenance["commit"], worker_timeout)
        report = comparator.compare(archives, metal)
        (output / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print("Captured pinned all-layer Metal output. Numerical parity remains Unchecked.")
    except (OSError, ValueError, KeyError, OverflowError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"All-layer capture stopped. Local output: {output}.\n{error}\n")


def main():
    capture(__doc__, TEST, "TETANUS_ALL_LAYERS", layer_compare,
            {"cpu_precision": first_token.PRECISION, "token": 0, "position": 0}, require_cpu=True)


if __name__ == "__main__":
    main()
