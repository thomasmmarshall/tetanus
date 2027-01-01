"""Blocked schedule, host telemetry and all-attempt accounting for Study 002."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
import re
import subprocess
import time

from harness import matched
import sessions


def host_sample():
    report = subprocess.check_output(["vm_stat"], text=True, timeout=5)
    size, = re.findall(r"^Mach Virtual Memory Statistics: \(page size of ([0-9]+) bytes\)$", report, re.M)
    pages, = re.findall(r"^Swapouts:[ \t]+(\d+)\.[ \t]*$", report, re.M)
    pressure = subprocess.check_output(
        ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True, timeout=5)
    return int(size), int(pages), int(pressure)


class Monitor:
    def __init__(self, sample, emit):
        self.sample, self.emit = sample, emit
        self.previous = None
        self.latest = None

    def read(self, scope, edge):
        self.latest = None
        try:
            size, pages, pressure = self.sample()
        except Exception:
            self.emit(dict(event="sample_error", scope=scope, edge=edge))
            raise
        self.latest = pages
        delta = pages - self.previous[1] if self.previous else 0
        self.emit(dict(event="sample", scope=scope, edge=edge, size=size, pages=pages,
                       pressure=pressure, delta=delta, increased=delta > 0))
        if (any(type(x) is not int for x in (size, pages, pressure))
                or size <= 0 or pages < 0 or pressure != 1
                or (self.previous and (self.previous[0] != size or delta != 0))):
            raise RuntimeError("host pressure or swap counter stop")
        self.previous = size, pages
        return pages

    @contextmanager
    def window(self, scope, deadline):
        start = time.monotonic_ns()
        before = self.read(scope, "before")
        try:
            if time.monotonic() >= deadline:
                raise TimeoutError(scope)
            yield
        finally:
            try:
                self.read(scope, "after")
            finally:
                self.emit(dict(event="window", scope=scope, elapsed_ns=time.monotonic_ns() - start,
                               swap_pages=None if self.latest is None else self.latest - before))
        if time.monotonic() >= deadline:
            raise TimeoutError(scope)


def validate_token(arm, request, proof):
    n = proof["prompt_tokens"]
    end = 151668 if arm.thinks else None
    lengths = proof["final_lengths"]
    if (set(lengths) != set(request.choices)
            or any(type(v) is not int or not 2 <= v <= request.final_limit for v in lengths.values())
            or type(n) is not int or n <= 0 or proof["end"] != 151645
            or proof["thought_end"] != end or proof["closure"] != ([end] if end else [])
            or proof["required"] != n + arm.reasoning_limit + int(arm.thinks) + request.final_limit
            or proof["required"] > request.context_limit
            or not re.fullmatch("[a-f0-9]{64}", proof["sha256"])):
        raise ValueError("invalid token attestation")


def key(arm, case):
    return arm.id + "/" + case.id


def execute(plan, model_dir, library, emit, *, approved=None, start=sessions.start, sample=host_sample):
    """Preflight unless a complete set of approved token attestations is supplied."""
    preflight = approved is None
    limits = plan.config["limits"]
    deadline = time.monotonic() + (1800 if preflight else limits["run_seconds"])
    monitor = Monitor(sample, emit)
    states = {key(arm, case): "unexecuted" for arm in plan.arms for case in plan.cases}
    if not preflight and set(approved) != set(states):
        raise ValueError("missing or extra preflight cells")
    attestations, rows = {}, []
    done = False
    try:
        with monitor.window("process", deadline):
            for sweep, (_, items) in enumerate(plan.sweeps(preflight)):
                with monitor.window(f"sweep/{sweep}", deadline), start(
                        model_dir, library, items[0][0], plan.config["settings"],
                        preflight, deadline, emit) as session:
                    for arm, index in items:
                        case = plan.cases[index]
                        ident = key(arm, case)
                        if states[ident] != "unexecuted":
                            raise ValueError("duplicate attempt")
                        request = plan.request(arm, index)
                        expected = None if preflight else approved[ident]
                        end = min(deadline, time.monotonic() + limits["cell_seconds"])
                        with monitor.window(ident, end):
                            states[ident] = "fatal_attempt"
                            emit(dict(event="attempt", cell=ident, sweep=sweep, seed=request.seed))
                            proof, receipt, runtime = session.cell(request, expected, end)
                            validate_token(arm, request, proof)
                            sessions.validate_runtime(runtime, plan.config["settings"])
                            if preflight:
                                if receipt is not None:
                                    raise ValueError("unexpected preflight generation")
                            else:
                                if expected != proof or receipt.prompt_tokens != proof["prompt_tokens"]:
                                    raise ValueError("cell differs from preflight")
                                matched._validate_receipt(request, receipt)
                                if receipt.boundary_tokens > int(arm.thinks):
                                    raise ValueError("unregistered delimiter length")
                                if (receipt.final_stop is matched.FinalStop.COMPLETE and
                                        receipt.final_tokens != proof["final_lengths"][receipt.answer]):
                                    raise ValueError("unexpected final token count")
                                correct = (receipt.final_stop is matched.FinalStop.COMPLETE
                                           and receipt.answer == case.expected)
                                row = matched.Row(case.id, case.family, arm.id, arm.reasoning_limit,
                                                  request.final_limit, request.seed, receipt, correct)
                        if preflight:
                            attestations[ident] = proof
                            states[ident] = "prepared"
                        else:
                            rows.append(row)
                            states[ident] = "verified"
                        emit(dict(event="verified", cell=ident, proof=proof, runtime=runtime,
                                  row=None if preflight else asdict(row)))
        done = all(status in ("verified", "prepared") for status in states.values())
        if not done:
            raise ValueError("incomplete schedule")
    finally:
        coverage = {}
        for arm in plan.arms:
            counts = Counter(unexecuted=0, fatal_attempt=0, verified=0, prepared=0)
            counts.update(states[key(arm, case)] for case in plan.cases)
            counts.update(planned=len(plan.cases), attempted=len(plan.cases) - counts["unexecuted"])
            if not preflight:
                verified = [row for row in rows if row.arm_id == arm.id]
                counts["correct"] = sum(row.correct for row in verified)
                counts["incorrect"] = len(verified) - counts["correct"]
                counts["complete"] = sum(row.receipt.final_stop is matched.FinalStop.COMPLETE
                                         for row in verified)
                counts["invalid_or_truncated"] = len(verified) - counts["complete"]
            coverage[arm.id] = dict(counts)
        emit(dict(event="ledger", completed=done, states=states, coverage=coverage))
    return attestations if preflight else rows
