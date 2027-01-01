"""Freeze three independent full-prefix CPU F64 draws for calibration only."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

from all_layers import clean_commit
import first_token as ft
from layer_compare import _unique_fields
from run_gguf import ACTIVATION_WIDTHS, VOCAB

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
from host_probe import HostProbe
from swap_monitor import Monitor

GGML = "c4c89acdfe0aa6bd4fddc01002b5d3a67b01758e32b0c1c1c5c794b9cfced624"
ORACLE = Path(__file__).with_name("gguf_oracle.py").resolve()
JOB_SECONDS, STAGE_SECONDS = 420, 120
NS = 1_000_000_000


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read_stage(directory, tokens, model):
    index = len(tokens) - 1
    proof = (directory / f"{index}.verification.json").read_bytes()
    raw = (directory / f"{index}.trace.json").read_bytes()
    identity = {k: model[k] for k in ("repo", "revision", "filename", "sha256")}
    if json.loads(proof, object_pairs_hook=_unique_fields) != dict(verified_model=identity, torch="2.0.1"):
        raise ValueError("wrong oracle model verification or PyTorch version")
    trace = json.loads(raw, object_pairs_hook=_unique_fields)
    if (not isinstance(trace, dict) or trace.keys() != {"tokens", "activations", "logits"}
            or trace["tokens"] != tokens or any(type(t) is not int for t in trace["tokens"])):
        raise ValueError("wrong oracle prefix")
    taps = trace["activations"]
    if not isinstance(taps, dict) or taps.keys() != ACTIVATION_WIDTHS.keys():
        raise ValueError("wrong oracle activation set")
    matrices = dict(taps, logits=trace["logits"])
    for name, width in dict(ACTIVATION_WIDTHS, logits=VOCAB).items():
        rows = matrices[name]
        if not isinstance(rows, list) or len(rows) != len(tokens):
            raise ValueError(f"wrong oracle row count for {name}")
        for row in rows:
            ft.checked_row(name, [row], width)
    last = {name: matrices[name][-1] for name in ft.WIDTHS}
    # max keeps the first occurrence. All IDs, including EOG, are eligible.
    winner = max(range(VOCAB), key=last["logits"].__getitem__)
    stage = dict(tokens=tokens.copy(), winner=winner, trace_sha256=digest(raw),
                 verification_sha256=digest(proof))
    return stage, last


def load_frozen(receipt_path, expected_sha256):
    """Verify an externally frozen receipt and reconstruct the prefix chain."""
    raw = receipt_path.read_bytes()
    if digest(raw) != expected_sha256:
        raise ValueError("wrong frozen receipt digest")
    receipt = json.loads(raw, object_pairs_hook=_unique_fields)
    model = ft.pin()
    if (not isinstance(receipt, dict) or receipt.get("model") != model
            or receipt.get("ggml_sha256") != GGML or receipt.get("schema") != "greedy-f64-calibration-v1"
            or not isinstance(receipt.get("stages"), list) or len(receipt["stages"]) != 3):
        raise ValueError("invalid frozen receipt")
    if receipt.get("resources_sha256") != ft.file_sha256(receipt_path.parent / "resources.json"):
        raise ValueError("frozen resource evidence mismatch")
    tokens, rows = [0], []
    for expected in receipt["stages"]:
        stage, last = read_stage(receipt_path.parent, tokens, model)
        # Compare JSON types too (false and 0 must not be interchangeable).
        if json.dumps(stage, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError("frozen oracle chain mismatch")
        tokens.append(stage["winner"])
        rows.append(last)
    return rows


def worker(output, model, ggml, tokens, probe, check_stop, record):
    index = len(tokens) - 1
    command = [sys.executable, "-B", str(ORACLE), "run", str(model), "--ggml", str(ggml),
               "--tokens", ",".join(map(str, tokens)), "--layers", "0,13,27",
               "--output", str(output / f"{index}.trace.json")]
    record.update(command=command, worker_exit_status=None)
    probe.sample()
    record["before_bytes"] = probe.swap_bytes
    try:
        with (output / f"{index}.verification.json").open("xb") as stdout, (
                output / f"{index}.stderr").open("xb") as stderr:
            probe.poll()
            stage_deadline = time.monotonic_ns() + STAGE_SECONDS * NS
            record["worker_exit_status"] = ft.launch(
                command, STAGE_SECONDS, check_stop, poll_worker=lambda pid: probe.poll(),
                stdout=stdout, stderr=stderr)
            if time.monotonic_ns() >= stage_deadline:
                raise ValueError("oracle worker deadline reached")
    except BaseException as exc:
        if isinstance(exc, (ft.ProcessStopped, subprocess.CalledProcessError)):
            record["worker_exit_status"] = exc.returncode
        record["worker_error"] = str(exc) or type(exc).__name__
        raise
    finally:
        if probe.error is None:
            try:
                probe.sample()
            except BaseException as exc:
                record["after_error"] = str(exc) or type(exc).__name__
                raise
            record["delta_bytes"] = probe.swap_bytes - record["before_bytes"]


def capture(output, model, ggml, commit, check_stop):
    deadline = time.monotonic_ns() + JOB_SECONDS * NS
    probe = HostProbe(output / "host", Monitor("correctness", deadline))
    resources = dict(workers=[], error=None)
    stages, tokens = [], [0]
    pin = ft.pin()
    try:
        try:
            probe.start()
            for _ in range(3):
                check_stop()
                record = {}
                resources["workers"].append(record)
                worker(output, model, ggml, tokens, probe, check_stop, record)
                check_stop()
                stage, _rows = read_stage(output, tokens, pin)
                stages.append(stage)
                tokens.append(stage["winner"])
                probe.poll()
        except BaseException as exc:
            last = resources["workers"][-1] if resources["workers"] else {}
            resources["primary_error"] = last.get("worker_error") or str(exc) or type(exc).__name__
            raise
        finally:
            probe.finish()
        check_stop()
    except BaseException as exc:
        resources["error"] = str(exc) or type(exc).__name__
        raise
    finally:
        if resources["workers"]:
            last = resources["workers"][-1]
            if "before_bytes" in last and "delta_bytes" not in last:
                last["partial_delta_bytes"] = probe.swap_bytes - last["before_bytes"]
        resources.update(page_bytes=probe.page_bytes, flagged=probe.flagged, swap_bytes=probe.swap_bytes)
        (output / "resources.json").write_text(json.dumps(resources, indent=2) + "\n")
        if probe.flagged:
            print(f"Flagged system swap increase of {probe.swap_bytes} bytes.", file=sys.stderr)
    if clean_commit(ft.ROOT) != commit or ft.file_sha256(ggml) != GGML:
        raise ValueError("oracle checkout or GGML changed")
    receipt = dict(schema="greedy-f64-calibration-v1", commit=commit, model=pin, ggml_sha256=GGML,
                   python=sys.version, host=platform.platform(), stages=stages,
                   resources_sha256=ft.file_sha256(output / "resources.json"))
    raw = (json.dumps(receipt, indent=2) + "\n").encode()
    check_stop()
    if time.monotonic_ns() >= deadline:
        raise ValueError("oracle job deadline reached")
    with (output / "receipt.json").open("xb") as stream:
        stream.write(raw)
    try:
        check_stop()
        if time.monotonic_ns() >= deadline:
            raise ValueError("oracle job deadline reached")
    except BaseException:
        (output / "receipt.json").rename(output / "aborted-receipt.json")
        raise
    return digest(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--released", action="store_true", required=True)
    for name in ("model", "ggml", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if sys.platform != "darwin" or platform.machine() != "arm64":
        parser.error("requires a physical Apple Silicon Mac")
    if ft.ROOT / "runs" not in output.parents:
        parser.error("use a fresh directory beneath ignored runs/")
    try:
        commit = clean_commit(ft.ROOT)
        ggml = args.ggml.resolve(strict=True)
        if ft.file_sha256(ggml) != GGML:
            raise ValueError("wrong GGML library")
        output.mkdir(mode=0o700, parents=True)
        with ft.termination_guard() as check_stop:
            frozen = capture(output, args.model.resolve(strict=True), ggml, commit, check_stop)
        print(f"Calibration receipt SHA-256 {frozen}")
    except (ValueError, OSError, KeyError, OverflowError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Greedy oracle stopped. See private evidence in {output}. {exc}\n")


if __name__ == "__main__":
    main()
