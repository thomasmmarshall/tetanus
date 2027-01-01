"""Release-gated single-token Metal capture against archived CPU and F64 controls."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import first_token
import layer_compare


TEST = "inspect::joined_zero::pinned_all_layers"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--released", action="store_true", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--cpu", required=True, type=Path)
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
        # This validates the model pin, archive digests and CPU replay against
        # the public receipt. Reuse those exact parsed rows after completion.
        archives = layer_compare.load_archives(args.cpu, args.reference, args.reference_verification)
        output.mkdir(parents=True)
        build, binary, digest = first_token.executable(output)
        command = [str(binary), "--exact", TEST, "--ignored"]
        provenance = {
            "model": archives.model, "hashes": archives.hashes,
            "cpu_precision": first_token.PRECISION, "reference_precision": "f64",
            "metal_precision": layer_compare.PRECISION, "token": 0, "position": 0,
            "warmups": 0, "build_command": build, "command": command,
            "binary_sha256": digest, "host": platform.platform(),
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
            "working_tree": subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True),
        }
        (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
        metal = output / "metal.json"
        env = {**os.environ, "TETANUS_ALL_LAYERS_RELEASE": "1", "TETANUS_ALL_LAYERS_TRACE": str(metal)}
        first_token.observed_run(command, output, env)
        report = layer_compare.compare(archives, metal)
        (output / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print("Captured pinned all-layer Metal output. Numerical parity remains Unchecked.")
    except (OSError, ValueError, KeyError, OverflowError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"All-layer capture stopped. Local output: {output}.\n{error}\n")


if __name__ == "__main__":
    main()
