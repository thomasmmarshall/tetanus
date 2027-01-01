"""Inventory exact development token lengths without inference or context allocation."""
import argparse
import json
import multiprocessing
import os
from pathlib import Path
import re
import signal
import socket
import sys
import time

from launch import command, metadata, stop
from live.adapter import validate_prepared
from live.native import RuntimeSettings, compile_shim
from plan import ARM_SPECS, assemble, digest, export, read_registration
from preflight.check import prepare_request, verify_checkpoint
from sessions import Channel, Session, fingerprint
from supervisor import Monitor, host_sample, key, validate_token


PROTOCOL = "vocabulary-inventory-v1"
CAPACITIES = (1024, 1536)


def tokenize_worker(pipe, models, library, checkpoint, runtime):
    from live.native import open_vocabulary

    try:
        with verify_checkpoint(checkpoint, models, uncached=True) as verified:
            with open_vocabulary(library, verified, runtime) as vocab:
                pipe.send(("ready", verified.artifact_id))
                while (request := pipe.recv()) is not None:
                    prepared = prepare_request(verified, request, vocab)
                    validate_prepared(request, prepared, vocab)
                    pipe.send(("token", fingerprint(prepared)))
        pipe.send(("closed",))
    finally:
        pipe.close()


def collect(session, monitor, scope, plan, items, deadline):
    if session.receive("ready", deadline) != (items[0][0].artifact_id,):
        raise ValueError("wrong inventory checkpoint")
    monitor.read(scope, "vocabulary_open")
    rows = []
    for arm, index in items:
        request = plan.request(arm, index)
        session.pipe.send(request, deadline)
        proof, = session.receive("token", deadline)
        validate_token(arm, request, proof)
        required = proof["required"]
        rows.append(dict(cell=key(arm, plan.cases[index]), arm=arm.id,
                         prompt_tokens=proof["prompt_tokens"], required=required,
                         reasoning_tokens=arm.reasoning_limit, closure_tokens=len(proof["closure"]),
                         final_tokens=request.final_limit, token_sha256=proof["sha256"],
                         fits={str(capacity): required <= capacity for capacity in CAPACITIES}))
    session.pipe.send(None, deadline)
    if session.receive("closed", deadline) != ():
        raise ValueError("invalid inventory worker close")
    session.process.join(max(0, deadline - time.monotonic()))
    if session.process.exitcode != 0:
        raise RuntimeError("inventory worker failed to exit cleanly")
    return rows


def summarize(rows, expected):
    seen = {row["cell"] for row in rows}
    if len(rows) != len(seen) or seen != expected:
        raise ValueError("incomplete or duplicated inventory roster")
    summary = {}
    for arm, _, _ in ARM_SPECS:
        subset = [row for row in rows if row["arm"] == arm]
        if len(subset) != 108:
            raise ValueError("wrong inventory arm size")
        summary[arm] = dict(cells=len(subset),
                            max_prompt=max(row["prompt_tokens"] for row in subset),
                            max_required=max(row["required"] for row in subset),
                            over={str(capacity): sum(not row["fits"][str(capacity)] for row in subset)
                                  for capacity in CAPACITIES})
    return summary


def measure(plan, models, library, emit, *, sample=host_sample):
    if plan.settings.context_limit != 2048 or plan.settings.final_limit != 16:
        raise ValueError("inventory requires the original registered context and final budget")
    controls = plan.config["settings"]
    runtime = RuntimeSettings(2048, controls["batch_size"], controls["threads"], False)
    monitor = Monitor(sample, emit)
    deadline = time.monotonic() + 180
    rows = []
    with monitor.window("inventory", deadline):
        for checkpoint, items in plan.sweeps(preflight=True):
            scope = f"vocabulary/{checkpoint.name}"
            with monitor.window(scope, deadline):
                parent, child = map(Channel, socket.socketpair())
                process = multiprocessing.get_context("spawn").Process(
                    target=tokenize_worker, args=(child, models, library, checkpoint, runtime))
                try:
                    process.start()
                    child.close()
                    rows.extend(collect(Session(parent, process), monitor, scope, plan, items, deadline))
                finally:
                    child.close()
                    parent.close()
                    if process.pid is not None:
                        if process.is_alive():
                            process.kill()
                        process.join()
                    process.close()
        expected = {key(arm, case) for arm in plan.arms for case in plan.cases}
        summary = summarize(rows, expected)
    for row in rows:
        emit(dict(event="cell", **row))
    emit(dict(event="inventory", cells=len(rows), arms=summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=(PROTOCOL,), required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--released-commit", required=True)
    parser.add_argument("--mac-slot-granted", action="store_true", required=True)
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.released_commit):
        parser.error("need an approved full commit")
    if not args.models.is_absolute() or args.models.is_symlink() or not args.models.is_dir():
        parser.error("need the trusted absolute model directory")
    if Path("runs").is_symlink():
        parser.error("runs must be local")
    if (Path(__file__).resolve().parents[2] != Path.cwd()
            or command("git", "rev-parse", "HEAD") != args.released_commit
            or command("git", "status", "--porcelain")):
        parser.error("expected clean released root")
    signal.signal(signal.SIGTERM, stop)
    os.umask(0o077)
    directory = Path("runs") / f"002-{PROTOCOL}-{args.released_commit}"
    directory.mkdir(parents=True, exist_ok=False)
    with (directory / "process.log").open("x") as log, (directory / "events.jsonl").open("x") as events:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)

        def emit(event):
            print(json.dumps(event, allow_nan=False), file=events, flush=True)

        try:
            plan = assemble(read_registration(), export())
            info = metadata(args.released_commit, plan)
            info.update(protocol=PROTOCOL, requested_outputs=0, requested_outputs_per_sequence=0)
            library = compile_shim(directory / "shim.dylib")
            emit(dict(event="launch", argv=sys.argv, inventory_protocol=PROTOCOL,
                      provenance=info, shim=digest(library.read_bytes())))
            measure(plan, args.models, library, emit)
        except BaseException as exc:
            emit(dict(event="aborted", error=type(exc).__name__))
            raise


if __name__ == "__main__":
    main()
