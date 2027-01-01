"""Separate single-checkpoint allocation diagnostic. No token plans or approvals."""
import argparse
import json
import multiprocessing
import os
from pathlib import Path
import re
import resource
import signal
import socket
import sys
import time

from harness.matched import Checkpoint
from launch import command, metadata, stop
from live.native import RuntimeSettings, compile_shim, open_model
from plan import assemble, digest, export, read_registration
from preflight.check import verify_checkpoint
from sessions import Channel, Session, validate_runtime
from supervisor import Monitor, host_sample


PHASES = ("spawn", "verified", "backend", "loaded", "allocated", "freed", "unloaded", "closed")
PROTOCOL = "instruct-context1024-v1"
DIAGNOSTIC_CONTEXT = 1024
MICROBATCH = 64


def probe(channel, models, library, artifact, controls, context=DIAGNOSTIC_CONTEXT,
          checkpoint=Checkpoint.INSTRUCT_2507, after_free=None):
    def edge(name):
        channel.send(("phase", name, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        if channel.recv() != ("continue", name):
            raise ValueError("invalid phase acknowledgement")

    try:
        edge("spawn")
        controls = dict(controls, context_limit=context)
        runtime = RuntimeSettings(controls["context_limit"], controls["batch_size"],
                                  controls["threads"], controls["metal"], microbatch=MICROBATCH)
        with verify_checkpoint(checkpoint, models, uncached=True) as verified:
            if verified.artifact_id != artifact:
                raise ValueError("wrong checkpoint identity")
            edge("verified")
            with open_model(library, verified, runtime, after_backend=lambda: edge("backend")) as model:
                edge("loaded")
                with model.open_context(runtime.context_limit, controls["seed"]):
                    validate_runtime(model.effective_settings, controls, diagnostic_microbatch=MICROBATCH)
                    edge("allocated")
                edge("freed")
                if after_free is not None:
                    after_free(channel, verified, model)
            edge("unloaded")
        edge("closed")
    finally:
        channel.close()


def supervise(session, monitor, emit, deadline):
    start = time.monotonic_ns()
    for expected in PHASES:
        name, peak = session.receive("phase", deadline)
        if name != expected or type(peak) is not int or peak <= 0:
            raise ValueError("unexpected allocation milestone")
        emit(dict(event="phase", name=name, peak_rss_bytes=peak,
                  elapsed_ns=time.monotonic_ns() - start))
        monitor.read("allocation", name)
        if time.monotonic() >= deadline:
            raise TimeoutError(name)
        session.pipe.send(("continue", name), deadline)
    session.process.join(max(0, deadline - time.monotonic()))
    if session.process.exitcode != 0:
        raise RuntimeError("diagnostic worker failed to exit cleanly")


def measure(models, library, artifact, controls, emit):
    monitor = Monitor(host_sample, emit)
    deadline = time.monotonic() + 180
    with monitor.window("allocation", deadline):
        parent, child = map(Channel, socket.socketpair())
        process = multiprocessing.get_context("spawn").Process(
            target=probe, args=(child, models, library, artifact, controls))
        try:
            process.start()
            child.close()
            supervise(Session(parent, process), monitor, emit, deadline)
        finally:
            child.close()
            parent.close()
            if process.pid is not None:
                if process.is_alive():
                    process.kill()
                process.join()
                emit(dict(event="joined", exitcode=process.exitcode))
            process.close()


def main(protocol=PROTOCOL, run=measure, context=DIAGNOSTIC_CONTEXT):
    def single(models, library, plan, emit):
        run(models, library, plan.arms[0].artifact_id, plan.config["settings"], emit)

    launch(protocol, single, context, __doc__)


def launch(protocol, run, context, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--protocol", choices=(protocol,), required=True)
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
    signal.signal(signal.SIGTERM, stop)
    os.umask(0o077)
    directory = Path("runs") / f"002-{protocol}-{args.released_commit}"
    directory.mkdir(parents=True, exist_ok=False)
    with (directory / "process.log").open("x") as log, (directory / "events.jsonl").open("x") as events:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)

        def emit(event):
            print(json.dumps(event, allow_nan=False), file=events, flush=True)

        try:
            if (Path(__file__).resolve().parents[2] != Path.cwd()
                    or command("git", "rev-parse", "HEAD") != args.released_commit
                    or command("git", "status", "--porcelain")):
                raise ValueError("expected clean released root")
            plan = assemble(read_registration(), export())
            info = metadata(args.released_commit, plan)
            library = compile_shim(directory / "shim.dylib")
            emit(dict(event="diagnostic", argv=sys.argv, diagnostic=protocol,
                      diagnostic_context=context,
                      logical_batch=plan.config["settings"]["batch_size"], microbatch=MICROBATCH,
                      provenance=info, shim=digest(library.read_bytes())))
            run(args.models, library, plan, emit)
        except BaseException as exc:
            emit(dict(event="aborted", error=type(exc).__name__))
            raise
        emit(dict(event="finished"))


if __name__ == "__main__":
    main()
