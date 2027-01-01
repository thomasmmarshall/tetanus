"""Release-gated physical first-token correctness capture. No timings."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import os
import subprocess
import sys

from run_gguf import ACTIVATION_WIDTHS, VOCAB, swap_snapshot, validate_registered_trace

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "qwen3-1.7b"
TEST = "inspect::first_token_slice::pinned::pinned_first_token"
PRECISION = "f32-f16-value"
WIDTHS = dict(
    [(name, width) for name, width in ACTIVATION_WIDTHS.items()
     if name.endswith(".residual") or name == "final_norm"],
    logits=VOCAB,
)


def pin():
    _, repo, revision, filename, length, digest = next(
        line.split() for line in (ROOT / "experiments/baseline-models.lock").read_text().splitlines()
        if line.split()[0] == MODEL_ID
    )
    return dict(repo=repo, revision=revision, filename=filename, bytes=int(length), sha256=digest)


def reference_rows(trace_path, verification_path, expected):
    verification_bytes = verification_path.read_bytes()
    verification = json.loads(verification_bytes)
    model = {key: expected[key] for key in ("repo", "revision", "filename", "sha256")}
    if verification.get("verified_model") != model or not isinstance(verification.get("torch"), str):
        raise ValueError("independent reference verification does not match the model pin")
    trace_bytes = trace_path.read_bytes()
    trace = validate_registered_trace(json.loads(trace_bytes), "calibration", trace_path.name)
    rows = {}
    for name, width in WIDTHS.items():
        matrix = trace["logits"] if name == "logits" else trace["activations"][name]
        rows[name] = checked_row(name, matrix[:1], width)
    return rows, {
        "reference_sha256": hashlib.sha256(trace_bytes).hexdigest(),
        "reference_verification_sha256": hashlib.sha256(verification_bytes).hexdigest(),
    }


def validated_rows(trace, expected, *, precision=PRECISION):
    if (not isinstance(trace, dict) or trace.get("tokens") != [0]
            or type(trace["tokens"][0]) is not int
            or trace.get("model_sha256") != expected["sha256"] or trace.get("precision") != precision):
        raise ValueError("candidate provenance differs from the pinned first-token contract")
    activations = trace.get("activations")
    if not isinstance(activations, dict) or activations.keys() != WIDTHS.keys() - {"logits"}:
        raise ValueError("missing or unexpected candidate activation rows")
    return {name: checked_row(name, matrix, WIDTHS[name])
            for name, matrix in {**activations, "logits": trace.get("logits")}.items()}


def checked_row(name, matrix, width):
    if (not isinstance(matrix, list) or len(matrix) != 1 or not isinstance(matrix[0], list)
            or len(matrix[0]) != width
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in matrix[0])):
        raise ValueError(f"{name}: expected one complete finite row of width {width}")
    return matrix[0]


def diagnostics(rows, reference):
    result = {}
    for name, row in rows.items():
        expected = checked_row(name, [reference[name]], len(row))
        differences = [actual - target for actual, target in zip(row, expected)]
        result[name] = {
            "max_abs": max(map(abs, differences)),
            "rms_abs": math.sqrt(math.fsum(value * value for value in differences) / len(row)),
        }
    result["logits"].update(
        candidate_argmax=max(range(len(rows["logits"])), key=rows["logits"].__getitem__),
        reference_argmax=max(range(len(reference["logits"])), key=reference["logits"].__getitem__),
    )
    return result


def pressure_snapshot(path):
    text = subprocess.check_output(["/usr/bin/memory_pressure", "-Q"], text=True)
    path.write_text(text)
    match = re.search(r"System-wide memory free percentage:\s*(\d+)%", text)
    if match is None or not 0 <= int(match[1]) <= 100:
        raise ValueError("missing or invalid macOS memory-free percentage")
    return int(match[1])


def observed_run(command, output, env):
    before_page, before = swap_snapshot(output / "vm-before.txt")
    before_free = pressure_snapshot(output / "pressure-before.txt")
    if before_free < 10:
        raise ValueError(f"preflight memory pressure: {before_free}% free")
    try:
        with (output / "worker.log").open("x") as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    finally:
        # Try each observation even if the other one fails.
        resources = dict(page_bytes=before_page, swapouts_before=before, memory_free_before=before_free)
        errors = []
        try:
            page, after = swap_snapshot(output / "vm-after.txt")
            resources.update(swapouts_after=after, swapout_delta_pages=after - before)
            if page != before_page or after < before:
                errors.append("swap counters changed format or reset")
            elif after > before:
                errors.append(f"swap-outs increased by {after - before} pages")
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            errors.append(str(error))
        try:
            free = pressure_snapshot(output / "pressure-after.txt")
            resources["memory_free_after"] = free
            if free < 10:
                errors.append(f"post-run memory pressure: {free}% free")
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            errors.append(str(error))
        resources["errors"] = errors
        (output / "resources.json").write_text(json.dumps(resources, indent=2) + "\n")
        if errors:
            raise ValueError("; ".join(errors))


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def executable(output):
    command = ["cargo", "test", "--locked", "--release", "--bin", "tetanus", "--no-run", "--message-format=json"]
    with (output / "build.stderr.txt").open("x") as error_log:
        process = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=error_log,
                                 text=True, check=True)
    artifacts = [json.loads(line) for line in process.stdout.splitlines()]
    binaries = [item["executable"] for item in artifacts if item.get("reason") == "compiler-artifact"
                and item.get("executable") and item["target"]["name"] == "tetanus" and item["profile"]["test"]]
    if len(binaries) != 1:
        raise ValueError("expected one release tetanus test executable")
    binary = Path(binaries[0]).resolve()
    return command, binary, file_sha256(binary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--released", action="store_true", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--reference-verification", type=Path)
    args = parser.parse_args()
    if sys.platform != "darwin" or platform.machine() != "arm64":
        parser.error("requires a physical Apple Silicon Mac")
    if bool(args.reference) != bool(args.reference_verification):
        parser.error("supply both reference paths together")
    output = args.output_dir.resolve()
    runs = ROOT / "runs"
    if not output.is_relative_to(runs) or output == runs:
        parser.error("output must be a new directory beneath this checkout's ignored runs/")
    try:
        expected = pin()
        reference, reference_hashes = None, {}
        if args.reference:
            reference, reference_hashes = reference_rows(args.reference, args.reference_verification, expected)
        output.mkdir(parents=True)
        command, binary, digest = executable(output)
        provenance = {
            "model": expected, "candidate_precision": PRECISION, "reference_precision": "f64" if reference else None,
            "token": 0, "position": 0, "warmups": 0, "build_command": command,
            "binary_sha256": digest, "host": platform.platform(),
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "working_tree": subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True),
        }
        provenance.update(reference_hashes)
        (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
        trace = output / "candidate.json"
        env = {**os.environ, "TETANUS_FIRST_TOKEN_RELEASE": "1", "TETANUS_FIRST_TOKEN_TRACE": str(trace)}
        observed_run([str(binary), "--exact", TEST, "--ignored"], output, env)
        rows = validated_rows(json.loads(trace.read_text()), expected)
        summary = {"parity": "Unchecked", "diagnostics": diagnostics(rows, reference) if reference else None}
        (output / "comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        print("Captured pinned first-token rows. Numerical parity: Unchecked.")
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"First-token capture stopped. Local output: {output}.\n{error}\n")


if __name__ == "__main__":
    main()
