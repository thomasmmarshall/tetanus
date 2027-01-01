"""Validate complete E01 arm directories before emitting E00 CSV on stdout."""

import csv
import io
import json
import sys
from itertools import groupby
from pathlib import Path

import calibrate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e01"))
import check_replay as replay


def contract(workload):
    manifest = replay.read_json(replay.MANIFEST)
    record = replay.expected(manifest)
    record["control"] = replay.control_settings(manifest)
    for section in (record, record["control"]):
        section["workloads"] = {workload: section["workloads"][workload]}
    return record


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate field {key}")
        result[key] = value
    return result


def records(path):
    rows = [json.loads(line, object_pairs_hook=unique)
            for line in path.read_text(encoding="utf-8").splitlines()]
    if len(rows) != 6 or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"{path}: expected six objects")
    return rows


def integer(row, key, minimum=1):
    value = row.get(key)
    if type(value) is not int or value < minimum:
        raise ValueError(f"invalid {key}")
    return value


class ArmValidator:
    def __init__(self):
        self.page_size = None
        self.previous_end = 0
        self.previous_swap = 0
        self.processes = set()
        self.contracts = {name: contract(name) for name in ("pp512", "tg128")}

    def validate(self, folder, requests):
        rows = []
        timings = records(folder / "requests.jsonl")
        environment = records(folder / "environment.jsonl")
        pid = None
        peak = peak_physical = 0
        for key, timing, env in zip(requests, timings, environment):
            workload, _, _, request = key
            for row in (timing, env):
                if row.get("workload") != workload or integer(row, "request", 0) != int(request):
                    raise ValueError(f"{key}: wrong workload or request")
            if timing.get("status") != "ok" or env.get("interrupted") is not False:
                raise ValueError(f"{key}: failed or interrupted")
            current = integer(env, "process_id")
            if pid is None:
                if current in self.processes:
                    raise ValueError(f"{key}: repeated process")
                self.processes.add(current)
                pid = current
            if current != pid:
                raise ValueError(f"{key}: process changed within arm")
            peak = integer(timing, "peak_rss_bytes", max(1, peak))
            physical = integer(timing, "phys_footprint_bytes")
            peak_physical = integer(timing, "peak_phys_footprint_bytes", max(physical, peak_physical))
            size = integer(timing, "page_size")
            if size & (size - 1) or self.page_size not in (None, size):
                raise ValueError(f"{key}: inconsistent page size")
            self.page_size = size
            elapsed = integer(timing, "elapsed_ns")
            if elapsed >= 2**63:
                raise ValueError(f"{key}: duration out of range")
            start = integer(env, "before_ns", max(1, self.previous_end))
            self.previous_end = integer(env, "after_ns", start + elapsed)
            pressure = "normal"
            for edge in ("before", "after"):
                if env.get("thermal_" + edge) not in ("nominal", "fair"):
                    raise ValueError(f"{key}: thermal stop or missing state")
                level = env.get("pressure_" + edge)
                if level not in ("normal", "elevated"):
                    raise ValueError(f"{key}: pressure stop or missing state")
                if level == "elevated":
                    pressure = level
            receipt = replay.read_json(folder / f"receipt-{request}.json")
            replay.require_match(self.contracts[workload], receipt, str(key))
            outer_before = integer(timing, "outer_swap_before_pages", 0)
            outer_after = integer(timing, "outer_swap_after_pages", 0)
            native_before = integer(timing, "swap_before_pages", 0)
            native_after = integer(timing, "swap_after_pages", 0)
            if ("outer_swap_error" in timing or integer(timing, "outer_swap_page_size") != size
                    or not outer_before <= native_before <= native_after <= outer_after < 2**64):
                raise ValueError(f"{key}: invalid swap boundaries")
            if outer_before < self.previous_swap:
                raise ValueError(f"{key}: decreasing system swap counters")
            self.previous_swap = outer_after
            rows.append((*key, elapsed, outer_before, outer_after, pressure, "ok"))
        return rows


def collect(root):
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(calibrate.FIELDS)
    expected_arms = {"-".join(key[:3]) for key in calibrate.schedule()}
    observed_arms = {entry.name for entry in root.iterdir() if entry.is_dir()}
    if observed_arms != expected_arms:
        raise ValueError("expected only the 40 scheduled arm directories")
    validator = ArmValidator()
    for arm, requests in groupby(calibrate.schedule(), lambda key: key[:3]):
        writer.writerows(validator.validate(root / "-".join(arm), requests))
    stream.seek(0)
    calibrate.analyze(stream)
    return stream.getvalue()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: collect.py ARM_DIRECTORY_ROOT")
    try:
        sys.stdout.write(collect(Path(sys.argv[1])))
    except (OSError, ValueError) as error:
        sys.exit(str(error))
