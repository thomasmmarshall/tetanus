"""Run the registered GGUF parity fixtures sequentially on a physical Mac."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys


EXPERIMENT = Path(__file__).resolve().parent
FIXTURES = (("calibration", "0,42,42"), ("held-out", "151935,271,0,271"))
LAYERS = "0,13,27"
CEILING = 1e-8
FLOOR = 1e-10
CALIBRATION_MULTIPLIER = 20.0
MAX_RSS_BYTES = 1024**3


def swap_snapshot(path):
    snapshot = subprocess.check_output(["/usr/bin/vm_stat"], text=True)
    path.write_text(snapshot)
    page_size = re.search(r"page size of (\d+) bytes", snapshot)
    swapouts = re.search(r"^Swapouts:\s*(\d+)\.$", snapshot, re.MULTILINE)
    if page_size is None or swapouts is None:
        raise ValueError("vm_stat did not report the page size and system swap-outs")
    return int(page_size[1]), int(swapouts[1])


def observed_run(command, output, stage, stdout_path):
    page_bytes, before = swap_snapshot(output / f"{stage}.vm-before.txt")
    stderr_path = output / f"{stage}.stderr.txt"
    with stdout_path.open("x") as stdout, stderr_path.open("x") as stderr:
        try:
            result = subprocess.run(["/usr/bin/time", "-l", *command], stdout=stdout, stderr=stderr)
        finally:
            after_page_bytes, after = swap_snapshot(output / f"{stage}.vm-after.txt")

    if after_page_bytes != page_bytes or after < before:
        raise ValueError(f"{stage}: vm_stat counters changed format or reset")
    stats = {
        "exit_status": result.returncode,
        "page_bytes": page_bytes,
        "swapouts_before": before,
        "swapouts_after": after,
        "swapout_delta_pages": after - before,
    }
    rss = re.findall(r"^\s*(\d+)\s+maximum resident set size\s*$",
                     stderr_path.read_text(), re.MULTILINE)
    if rss:
        stats["peak_rss_bytes"] = int(rss[-1])
    (output / f"{stage}.resources.json").write_text(json.dumps(stats, indent=2) + "\n")
    if after > before:
        print(f"{stage} system swap-outs increased by {after - before} pages", file=sys.stderr)
    result.check_returncode()
    if not rss or stats["peak_rss_bytes"] > MAX_RSS_BYTES:
        raise ValueError(f"{stage}: absent peak RSS or peak RSS above {MAX_RSS_BYTES} bytes")


def compare(output, fixture, oracle_json, rust_json, activation_limit, logit_limit):
    comparison = output / f"{fixture}.comparison.json"
    with comparison.open("x") as stream:
        subprocess.run(
            [sys.executable, "-B", str(EXPERIMENT / "gguf_oracle.py"), "compare", str(oracle_json),
             str(rust_json), "--activation-atol", str(activation_limit),
             "--logit-atol", str(logit_limit), "--top-k", "10", "--min-top-k-overlap", "1.0"],
            stdout=stream, check=True,
        )
    return json.loads(comparison.read_text())


def calibrated_limit(error):
    return min(CEILING, max(FLOOR, CALIBRATION_MULTIPLIER * error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--ggml", required=True, type=Path)
    parser.add_argument("--rust-exe", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("the registered resource measurements require macOS")
    output = args.output_dir.resolve()
    try:
        output.mkdir(parents=True)
        limits = (CEILING, CEILING)
        for fixture, tokens in FIXTURES:
            rust_stage, oracle_stage = f"rust-{fixture}", f"oracle-{fixture}"
            rust_json = output / f"{rust_stage}.json"
            oracle_json = output / f"{oracle_stage}.json"
            model_args = [str(args.model), "--tokens", tokens, "--layers", LAYERS]
            observed_run(
                [str(args.rust_exe.resolve()), *model_args], output, rust_stage, rust_json
            )
            observed_run(
                [sys.executable, "-B", str(EXPERIMENT / "gguf_oracle.py"), "run", *model_args,
                 "--ggml", str(args.ggml), "--output", str(oracle_json)],
                output, oracle_stage, output / f"{oracle_stage}.verification.json",
            )
            report = compare(output, fixture, oracle_json, rust_json, *limits)
            if fixture == "calibration":
                limits = (
                    calibrated_limit(max(item["max_abs"] for item in report["activations"].values())),
                    calibrated_limit(report["logits"]["max_abs"]),
                )
                (output / "held-out.limits.json").write_text(json.dumps(
                    {"activation_atol": limits[0], "logit_atol": limits[1]}, indent=2
                ) + "\n")
            print(f"{fixture} parity passed")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"GGUF parity stopped. See {output}.\n{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
