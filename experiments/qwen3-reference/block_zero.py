"""Release-gated joined CPU/Metal block-zero correctness capture. No timings."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys

from first_token import ROOT, executable, observed_run, pin


TEST = "inspect::joined_zero::pinned_block_zero"
# Mirrors POSITION_ZERO_TAPS in crates/tetanus-cli/tests/support/synthetic_block.rs.
SHAPES = {
    "q_norm": (16, 128),
    "k_norm": (8, 128),
    "q_rope": (16, 128),
    "k_rope": (8, 128),
    "v": (8, 128),
    "k_cache": (8, 128),
    "v_cache": (8, 128),
    "attention": (16, 128),
    "residual": (1, 2048),
}


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate trace key: {key}")
        result[key] = value
    return result


def f32_row(values, width, label):
    if not isinstance(values, list) or len(values) != width:
        raise ValueError(f"{label}: expected {width} flat values")
    row = []
    for index, value in enumerate(values):
        try:
            if type(value) not in (int, float):
                raise ValueError
            # Rust serializes F32 to its shortest round-trip decimal. Restore
            # the stored precision before widening for diagnostics or F16 rounding.
            rounded = struct.unpack("<f", struct.pack("<f", value))[0]
            if not math.isfinite(rounded):
                raise ValueError
        except (OverflowError, ValueError, struct.error):
            raise ValueError(f"{label}[{index}]: expected a finite F32 value") from None
        row.append(rounded)
    return row


def check_cache(arm, taps, source_name, cache_name, ignore_zero_sign=False):
    for index, (source, stored) in enumerate(zip(taps[source_name], taps[cache_name])):
        try:
            expected = struct.pack("<e", source)
            actual = struct.pack("<e", stored)
            widened = struct.unpack("<e", actual)[0]
            same_zero = ignore_zero_sign and stored == 0 and struct.unpack("<e", expected)[0] == 0
            if widened == stored and (expected == actual or same_zero):
                continue
        except (OverflowError, struct.error):
            pass
        raise ValueError(f"{arm}.{cache_name}[{index}]: differs from exact same-arm F16 rounding")


def validated_taps(trace):
    if not isinstance(trace, dict) or trace.keys() != {"cpu", "metal"}:
        raise ValueError("expected exactly the cpu and metal trace arms")
    arms = {}
    for arm, taps in trace.items():
        if not isinstance(taps, dict) or taps.keys() != SHAPES.keys():
            raise ValueError(f"{arm}: missing or unexpected position-zero taps")
        arms[arm] = {
            name: f32_row(taps[name], rows * cols, f"{arm}.{name}")
            for name, (rows, cols) in SHAPES.items()
        }
        check_cache(arm, arms[arm], "v", "v_cache")
        # At position zero the Metal K tap aliases pre-RoPE K. Identity
        # arithmetic may change the sign of zero in the cache write.
        check_cache(arm, arms[arm], "k_rope", "k_cache", ignore_zero_sign=True)
    return arms


def diagnostics(arms):
    result = {}
    for name, (rows, cols) in SHAPES.items():
        errors = [abs(actual - expected)
                  for actual, expected in zip(arms["metal"][name], arms["cpu"][name])]
        worst = max(range(len(errors)), key=errors.__getitem__)
        first = next((i for i, error in enumerate(errors) if error != 0), None)
        result[name] = dict(
            rows=rows, cols=cols, count=len(errors), max_abs=errors[worst],
            rms_abs=math.sqrt(math.fsum(error * error for error in errors) / len(errors)),
            worst=divmod(worst, cols), first_difference=divmod(first, cols) if first is not None else None,
        )
    return result


def capture(description, test, env_prefix, case, compare):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--released", action="store_true", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if sys.platform != "darwin" or platform.machine() != "arm64":
        parser.error("requires a physical Apple Silicon Mac")
    output = args.output_dir.resolve()
    runs = ROOT / "runs"
    if not output.is_relative_to(runs) or output == runs:
        parser.error("output must be a new directory beneath this checkout's ignored runs/")
    try:
        expected = pin()
        output.mkdir(parents=True)
        build_command, binary, digest = executable(output)
        command = [str(binary), "--exact", test, "--ignored"]
        provenance = {
            "model": expected, "cpu_precision": "f32-f16-value",
            "metal_precision": "f32-f16-value", "block": 0, **case, "warmups": 0, "build_command": build_command,
            "command": command, "binary_sha256": digest, "host": platform.platform(),
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "working_tree": subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True),
        }
        (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
        trace = output / "trace.json"
        env = {**os.environ, f"{env_prefix}_RELEASE": "1", f"{env_prefix}_TRACE": str(trace)}
        observed_run(command, output, env)
        trace_bytes = trace.read_bytes()
        trace_data = json.loads(trace_bytes, object_pairs_hook=unique_object)
        summary = {
            "parity": "Unchecked", "trace_sha256": hashlib.sha256(trace_bytes).hexdigest(),
            "diagnostics": compare(trace_data),
        }
        (output / "comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        print("Captured pinned CPU and Metal block-zero taps. Numerical parity: Unchecked.")
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Block-zero capture stopped. Local output: {output}.\n{error}\n")


def main():
    capture(__doc__, TEST, "TETANUS_BLOCK_ZERO", {"token": 0, "position": 0},
            lambda data: diagnostics(validated_taps(data)))


if __name__ == "__main__":
    main()
