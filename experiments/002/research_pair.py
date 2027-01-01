"""Check two pinned vocabularies after empty context allocation. No generation."""
from dataclasses import replace
import multiprocessing
import socket
import time

import diagnose
import memory
from harness.matched import Checkpoint
from live.adapter import validate_prepared
from plan import canonical, digest
from preflight.check import prepare_request
from sessions import Channel, fingerprint
from supervisor import key, validate_token


PROTOCOL = "research-pair768-v1"
EXPECTED = {
    108: "dcd59903f1fa551e832b7870a00284def1b54e68aeb70222e0491a80ab520159",
    324: "3679db4a64e7feb5ac05e6e88e9ee30592e42229d408fff2b36a25d48b272763",
}


def tokenize(pipe, verified, model):
    while (request := pipe.recv()) is not None:
        prepared = prepare_request(verified, request, model)
        validate_prepared(request, prepared, model)
        pipe.send(("token", fingerprint(prepared)))


def collect(session, host, deadline, plan, items, proofs, emit):
    for arm, index in items:
        host.poll()
        cell = key(arm, plan.cases[index])
        if cell in proofs:
            raise ValueError("duplicate cell")
        request = replace(plan.request(arm, index), context_limit=memory.CONTEXT)
        emit(dict(event="attempt", cell=cell))
        end = min(deadline, time.monotonic() + 5)
        session.pipe.send(request, min(end, time.monotonic() + memory.POLL))
        proof, = session.receive("token", end)
        validate_token(arm, request, proof)
        proofs[cell] = proof["sha256"]
        emit(dict(event="proof", cell=cell, proof=proof))
    session.pipe.send(None, min(deadline, time.monotonic() + memory.POLL))


def sweep(models, library, plan, checkpoint, items, host, deadline, proofs, emit):
    artifact = items[0][0].artifact_id
    left, right = socket.socketpair()
    parent, child = memory.ObservedChannel(left, host), Channel(right)
    process = multiprocessing.get_context("spawn").Process(
        target=diagnose.probe, args=(child, models, library, artifact, plan.config["settings"],
                                     memory.CONTEXT, checkpoint, tokenize))

    def after_free(session, sampler, end):
        collect(session, sampler, end, plan, items, proofs, emit)

    memory.run_worker(process, parent, child, host, emit, deadline,
                      after_free=after_free, shared=True)


def check(proofs, count):
    actual = digest(canonical(proofs).encode())
    if len(proofs) != count or actual != EXPECTED[count]:
        raise ValueError("cell fingerprints differ from vocabulary inventory")
    return actual


def execute(models, library, plan, host, deadline, emit):
    if memory.CONTEXT != 768 or diagnose.MICROBATCH != 64:
        raise ValueError("research capacity drift")
    proofs = {}
    roster = {key(arm, case) for arm in plan.arms for case in plan.cases}
    try:
        host.start()
        sweeps = list(plan.sweeps(preflight=True))
        if (len(roster) != 324 or [cp for cp, _ in sweeps] !=
                [Checkpoint.INSTRUCT_2507, Checkpoint.THINKING_2507]):
            raise ValueError("unexpected checkpoint order or roster")
        for (checkpoint, items), count in zip(sweeps, (108, 324)):
            emit(dict(event="checkpoint", name=checkpoint.name))
            sweep(models, library, plan, checkpoint, items, host, deadline, proofs, emit)
            actual = check(proofs, count)
            emit(dict(event="inventory", cells=count, sha256=actual))
            if count == 108:
                host.sample()
        if set(proofs) != roster:
            raise ValueError("incomplete research roster")
    except BaseException as exc:
        try:
            host.finish()
        except BaseException as closing:
            emit(dict(event="terminal_exception", error=str(closing),
                      terminal_error=host.terminal_error))
        emit(dict(event="incomplete", reason=str(exc), received=len(proofs),
                  missing=sorted(roster - proofs.keys())))
        raise
    host.finish()
    emit(dict(event="research", cells=len(proofs), swap_bytes=host.swap_bytes, flagged=host.flagged))


def measure(models, library, plan, emit):
    if digest(canonical(plan.config).encode()) != (
            "6803b4e1ca74607c94211beb37ae53b5a657265c6d2ea1b1b702568436826b90"):
        raise ValueError("unexpected registration")
    deadline = time.monotonic_ns() + memory.LIMIT_NS
    host = memory.HostProbe(library.parent / "host", memory.Monitor("research", deadline))
    emit(dict(event="budget", deadline_ns=deadline, mode="research"))
    execute(models, library, plan, host, deadline / 1e9, emit)


if __name__ == "__main__":
    diagnose.launch(PROTOCOL, measure, memory.CONTEXT, __doc__)
