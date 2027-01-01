"""Replay private HostProbe receipts independently of the live monitor."""

import argparse
import json
import re
from pathlib import Path

SECOND = 10**9
MIB = 2**20
MODES = ("memory", "correctness", "research", "performance", "production")
POLICIES = ("v1", "v2")
EDGES = "start|poll|forced|finish"
RECORD = re.compile(rf"([0-9]{{6,}})-({EDGES})\.json")
CAPTURE = re.compile(rf"([0-9]{{6,}})-({EDGES})-(vm|pressure)\.(stdout|stderr)")
STATUS = {"samples", "terminal", "error", "terminal_error", "page_bytes", "swap_bytes", "flagged"}
CORE = {"edge", "started_ns", "swap_bytes", "flagged"}
COUNTER = {"page_bytes", "swapouts_pages"}
ACCEPTANCE = {"completed_ns", "pressure_level"}


class Invalid(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise Invalid(reason)


def natural(value):
    return type(value) is int and value >= 0


def u64(value):
    return natural(value) and value < 2**64


def error_marker(value):
    return value is None or (type(value) is str and bool(value))


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate-json-key")
        result[key] = value
    return result


def read_json(path):
    record = json.loads(path.read_bytes(), object_pairs_hook=unique_object)
    require(type(record) is dict, "invalid-json-object")
    return record


def decode_vm(raw):
    header = b"Mach Virtual Memory Statistics: (page size of "
    sizes = [line[len(header):-7] for line in raw.split(b"\n")
             if line.startswith(header) and line.endswith(b" bytes)")]
    counts = [line[9:].strip(b" \t")[:-1] for line in raw.split(b"\n")
              if line.startswith((b"Swapouts: ", b"Swapouts:\t")) and line.rstrip(b" \t").endswith(b".")]
    if len(sizes) != 1 or len(counts) != 1 or not all(x.isdigit() for x in sizes + counts):
        return None
    size, pages = int(sizes[0]), int(counts[0])
    if not u64(size) or not size or size & (size - 1) or not u64(pages):
        return None
    return size, pages


def shape(row, edge):
    extra = row.keys() - CORE - {"error"}
    require(CORE <= row.keys() and extra in (set(), COUNTER, COUNTER | ACCEPTANCE), "invalid-record-fields")
    require(row["edge"] == edge and u64(row["started_ns"]), "invalid-record-identity")
    require("error" not in row or (type(row["error"]) is str and bool(row["error"])), "invalid-error-marker")
    require("error" in row or extra == COUNTER | ACCEPTANCE, "missing-success-fields")
    require(natural(row["swap_bytes"]) and type(row["flagged"]) is bool, "invalid-swap-summary")


def read_capture(directory, label, kind, recorded):
    prefix = directory / f"{label}-{kind}"
    out = prefix.with_suffix(".stdout")
    err = prefix.with_suffix(".stderr")
    require(not err.exists() or out.is_file(), "orphan-probe-stderr")
    require(not recorded or (out.is_file() and err.is_file()), "missing-raw-capture")
    return out.read_bytes() if out.is_file() else None


def record_values(directory, label, row):
    has_vm = COUNTER <= row.keys()
    has_pressure = ACCEPTANCE <= row.keys()
    raw_vm = read_capture(directory, label, "vm", has_vm)
    raw_pressure = read_capture(directory, label, "pressure", has_pressure)
    require(has_vm or raw_pressure is None, "pressure-without-counter")
    if has_vm:
        size, pages = row["page_bytes"], row["swapouts_pages"]
        require(u64(size) and u64(pages) and decode_vm(raw_vm) == (size, pages), "counter-stdout-mismatch")
    if has_pressure:
        level = row["pressure_level"]
        require(type(level) is int and level in (1, 2, 4)
                and raw_pressure in (str(level).encode(), f"{level}\n".encode()), "pressure-stdout-mismatch")
        require(u64(row["completed_ns"]) and row["completed_ns"] >= row["started_ns"], "invalid-probe-interval")


def rule(row, history, mode, deadline, policy):
    now = row["completed_ns"]
    if now - row["started_ns"] >= 2 * SECOND:
        return "probe-deadline"
    if deadline is not None and now >= deadline:
        return "job-deadline"
    if history and now - history[-1]["completed_ns"] > 3 * SECOND:
        return "sample-gap"
    if row["pressure_level"] == 4:
        return "critical-pressure"
    if not history:
        return "baseline-pressure" if row["pressure_level"] != 1 else None
    previous = history[-1]
    if now == previous["completed_ns"]:
        return "duplicate-observation"
    if row["page_bytes"] != previous["page_bytes"]:
        return "page-size-change"
    if row["swapouts_pages"] < previous["swapouts_pages"]:
        return "counter-reset"
    if row["pressure_level"] == 2:
        last_normal = next(i for i in range(len(history) - 1, -1, -1) if history[i]["pressure_level"] == 1)
        warning = history[last_normal + 1]["completed_ns"] if last_normal + 1 < len(history) else now
        if now - warning >= 3 * SECOND:
            return "sustained-warning"
    total = row["swap_bytes"]
    if policy == "v2":
        return "v2-cumulative-swap" if total >= 1024 * MIB else None
    if window_bytes(row, history) >= 128 * MIB:
        return "window-swap"
    if total >= 256 * MIB:
        return "cumulative-swap"
    if mode == "research" and total >= 64 * MIB:
        return "research-swap"
    if mode == "performance" and total:
        return "performance-swap"
    return None


def window_bytes(row, history):
    cutoff = row["completed_ns"] - 10 * SECOND
    anchor = next((r for r in reversed(history) if r["completed_ns"] <= cutoff), history[0])
    return (row["swapouts_pages"] - anchor["swapouts_pages"]) * row["page_bytes"]


def recorded_rule(reason):
    exact = {
        "host probe deadline reached": "probe-deadline",
        "job deadline reached": "job-deadline",
        "swap telemetry sample gap exceeded 3 seconds": "sample-gap",
        "critical memory pressure": "critical-pressure",
        "baseline memory pressure must be normal": "baseline-pressure",
        "duplicate swap sample timestamp": "duplicate-observation",
        "system page size changed": "page-size-change",
        "absolute swap-out counter decreased": "counter-reset",
        "warning memory pressure sustained for 3 seconds": "sustained-warning",
    }
    if reason in exact:
        return exact[reason]
    if reason is not None:
        for pattern, code in (
            (r"runaway swap: [0-9]+ bytes in the trailing window", "window-swap"),
            (r"runaway swap: [0-9]+ cumulative bytes", "cumulative-swap"),
            (r"v2 cumulative swap limit reached: [0-9]+ bytes", "v2-cumulative-swap"),
            (r"research swap limit reached: [0-9]+ bytes", "research-swap"),
            (r"performance requires zero additional swap: [0-9]+ bytes", "performance-swap"),
        ):
            if re.fullmatch(pattern, reason):
                return code
    return None


def stop_evidence(sample, reason, observed, *, independent_deadline):
    recorded = recorded_rule(reason)
    unverified_deadline = recorded == "job-deadline" and not independent_deadline
    if sample is None:
        code = "unverified-status-only-stop"
    else:
        code = recorded if recorded == observed and recorded is not None else "unverified-recorded-stop"
    return {"sample": sample, "rule": code, "recorded_rule": recorded,
            "observed_rule": None if sample is None else observed,
            "deadline_unverified": unverified_deadline}


def inventory(directory):
    rows = []
    captures = set()
    for path in directory.iterdir():
        if path.name in ("status.json", "status.tmp"):
            continue
        match = RECORD.fullmatch(path.name)
        if match:
            rows.append((int(match[1]), match[2], path))
        else:
            match = CAPTURE.fullmatch(path.name)
            require(match is not None, "unexpected-artifact")
            captures.add(path.name.rsplit("-", 1)[0])
    rows.sort()
    for index, (number, edge, path) in enumerate(rows, 1):
        require(number == index and path.stem == f"{index:06d}-{edge}", "invalid-sample-number")
        require((edge == "start") == (index == 1), "invalid-start-position")
        require(edge != "finish" or index == len(rows), "invalid-terminal-position")
        captures.discard(path.stem)
    require(not captures, "orphan-probe-capture")
    return rows


def status_record(directory):
    path = directory / "status.json"
    if not path.exists():
        return None
    status = read_json(path)
    require(status.keys() == STATUS and natural(status["samples"])
            and type(status["terminal"]) is bool and type(status["flagged"]) is bool
            and natural(status["swap_bytes"]) and error_marker(status["error"])
            and error_marker(status["terminal_error"])
            and (status["page_bytes"] is None or u64(status["page_bytes"])), "invalid-status")
    return status


def interval_rate(previous, current, index):
    if previous is None or "completed_ns" not in previous or "completed_ns" not in current:
        return None
    elapsed = current["completed_ns"] - previous["completed_ns"]
    pages = current["swapouts_pages"] - previous["swapouts_pages"]
    if elapsed <= 0 or pages < 0 or current["page_bytes"] != previous["page_bytes"]:
        return None
    return {"from_sample": index - 1, "to_sample": index,
            "swap_bytes": pages * current["page_bytes"], "elapsed_ns": elapsed}


def replay(directory, mode, job_status, deadline, *, policy="v1"):
    require(policy in POLICIES, "invalid-policy")
    status = status_record(directory)
    entries = inventory(directory)
    history = []
    previous = None
    baseline = None
    first = None
    first_text = None
    terminal = None
    terminal_text = None
    maximum = 0
    last_counter = None
    late = []
    rates = []
    for index, edge, path in entries:
        row = read_json(path)
        shape(row, edge)
        record_values(directory, path.stem, row)
        if previous is not None:
            require(row["started_ns"] >= previous.get("completed_ns", previous["started_ns"]),
                    "overlapping-probes")
            if edge == "poll":
                interval = row["started_ns"] - previous["started_ns"]
                require(interval >= SECOND, "early-poll")
                if interval > SECOND:
                    late.append({"sample": index, "late_ns": interval - SECOND})
        rate = interval_rate(previous, row, index)
        if rate is not None:
            rates.append(rate)
        if edge == "start" and COUNTER <= row.keys():
            baseline = row["page_bytes"], row["swapouts_pages"]
        if baseline and row.get("page_bytes") == baseline[0]:
            maximum = max(maximum, (row["swapouts_pages"] - baseline[1]) * baseline[0])
        require((maximum, maximum > 0) == (row["swap_bytes"], row["flagged"]), "swap-summary-mismatch")

        explicit = row.get("error")
        status_only = (edge == "finish" and first is None and status is not None
                       and status["error"] is not None and status["error"] != explicit)
        if status_only:
            first_text = status["error"]
            first = stop_evidence(None, first_text, None, independent_deadline=deadline is not None)
        require(first is None or edge == "finish", "activity-after-stop")
        inferred = rule(row, history, mode, deadline, policy) if ACCEPTANCE <= row.keys() else None
        recorded = recorded_rule(explicit)
        if recorded not in (None, "probe-deadline"):
            require(ACCEPTANCE <= row.keys(), "monitor-error-without-observation")
        if inferred == "probe-deadline":
            require(explicit is not None, "unrecorded-probe-deadline")
            require(recorded == inferred, "recorded-stop-contradiction")
        elif recorded == "probe-deadline" and ACCEPTANCE <= row.keys():
            raise Invalid("recorded-stop-contradiction")
        if first is not None:
            require(recorded in (None, "probe-deadline"), "monitor-error-after-stop")
        if first is None:
            require(inferred is None or explicit is not None, "unrecorded-observed-stop")
            if explicit is not None:
                first = stop_evidence(index, explicit, inferred, independent_deadline=deadline is not None)
                if ACCEPTANCE <= row.keys() and first["recorded_rule"] and not first["deadline_unverified"]:
                    require(first["recorded_rule"] == inferred, "recorded-stop-contradiction")
                    if inferred in ("window-swap", "cumulative-swap", "v2-cumulative-swap", "research-swap", "performance-swap"):
                        expected_bytes = window_bytes(row, history) if inferred == "window-swap" else maximum
                        reported_bytes = int(re.search(r"([0-9]+) (?:cumulative )?bytes", explicit)[1])
                        require(reported_bytes == expected_bytes, "recorded-stop-byte-mismatch")
                first_text = explicit
            else:
                history.append(row)
        if edge == "finish":
            terminal_text = explicit
            counter = (row["page_bytes"], row["swapouts_pages"]) if COUNTER <= row.keys() else None
            size_changed = bool(counter and last_counter and counter[0] != last_counter[0])
            reset = bool(counter and last_counter and not size_changed and counter[1] < last_counter[1])
            terminal = {"sample": index, "error_recorded": explicit is not None, "recorded_rule": recorded_rule(explicit),
                        "swap_bytes": maximum, "observed_rule": inferred,
                        "critical_pressure": row.get("pressure_level") == 4,
                        "page_size_changed": size_changed, "counter_decreased": reset}
        if COUNTER <= row.keys():
            last_counter = row["page_bytes"], row["swapouts_pages"]
        previous = row

    status_matches = status is not None and status["samples"] == len(entries)
    if status_matches:
        if first is None and status["error"] is not None and terminal is None:
            first_text = status["error"]
            first = stop_evidence(None, first_text, None, independent_deadline=deadline is not None)
        require(status["terminal"] == (terminal is not None)
                and status["error"] == first_text and status["terminal_error"] == terminal_text
                and status["page_bytes"] == (baseline[0] if baseline else None)
                and (status["swap_bytes"], status["flagged"]) == (maximum, maximum > 0), "status-summary-mismatch")
    elif status:
        require(status["samples"] < len(entries) and not status["terminal"], "invalid-status-count")
    complete = (job_status == "completed" and status_matches and terminal is not None and first is None)
    return {"classification": "valid" if complete else "stopped-or-incomplete",
            "worker_status": job_status, "policy": policy, "deadline": "supplied" if deadline is not None else "unverified",
            "samples": len(entries), "swap_bytes": maximum, "flagged": maximum > 0,
            "swap_baseline": "recorded" if baseline else "unknown",
            "production_target_missed": mode == "production" and maximum > 0,
            "performance_target_missed": mode == "performance" and maximum > 0,
            "first_host_stop": first, "terminal": terminal, "late_polls": late, "swap_rates": rates,
            "unverified": ["poll-history", "cancellation", "teardown", "provenance"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host_dir", type=Path)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--policy", choices=POLICIES, default="v1")
    parser.add_argument("--status", choices=("completed", "stopped"), required=True)
    parser.add_argument("--deadline-ns", type=int)
    args = parser.parse_args(argv)
    if args.deadline_ns is not None and (not u64(args.deadline_ns) or not args.deadline_ns):
        parser.error("deadline must be a positive unsigned 64-bit nanosecond value")
    try:
        result = replay(args.host_dir, args.mode, args.status, args.deadline_ns, policy=args.policy)
    except Invalid as error:
        result = {"classification": "invalid", "reason": str(error)}
    except (OSError, ValueError, RecursionError):
        result = {"classification": "invalid", "reason": "unreadable-or-invalid-artifact"}
    print(json.dumps(result))
    return 0 if result["classification"] == "valid" else 1


if __name__ == "__main__":
    raise SystemExit(main())
