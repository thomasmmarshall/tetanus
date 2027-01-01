"""Prospective empty-context diagnostic. No decode, approvals or retries."""
import multiprocessing
from pathlib import Path
import select
import socket
import sys
import time

import diagnose
from sessions import Channel, Session

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
from host_probe import HostProbe
from swap_monitor import Monitor


PROTOCOL = "instruct-memory768-v1"
CONTEXT = 768
POLL = 0.1
LIMIT_NS = 180_000_000_000


class ObservedChannel(Channel):
    """Poll even when a worker stalls partway through a length or payload."""

    def __init__(self, sock, host):
        super().__init__(sock)
        self.host = host

    def _read(self, size, deadline):
        data = bytearray()
        while len(data) < size:
            self.host.poll()
            self._timeout(deadline)
            if not select.select([self.sock], [], [], min(POLL, self.sock.gettimeout()))[0]:
                continue
            self._timeout(deadline)
            chunk = self.sock.recv(size - len(data))
            if not chunk:
                raise EOFError("incomplete allocation frame")
            data.extend(chunk)
        return data


def supervise(session, host, emit, deadline, after_free=None):
    for expected in diagnose.PHASES:
        name, peak = session.receive("phase", deadline)
        if name != expected or type(peak) is not int or peak <= 0:
            raise ValueError("unexpected allocation milestone")
        emit(dict(event="phase", name=name, peak_rss_bytes=peak, time_ns=time.monotonic_ns()))
        host.sample()
        session.pipe.send(("continue", name), min(deadline, time.monotonic() + POLL))
        if name == "freed" and after_free is not None:
            after_free(session, host, deadline)
    while session.process.exitcode is None:
        host.poll()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("worker exit")
        session.process.join(min(POLL, remaining))
    if session.process.exitcode != 0:
        raise RuntimeError("diagnostic worker failed")


def run_worker(process, parent, child, host, emit, deadline, *, after_free=None, shared=False):
    failure = None
    try:
        if not shared:
            host.start()
        process.start()
        child.close()
        supervise(Session(parent, process), host, emit, deadline, after_free)
    except BaseException as exc:
        failure = exc
        raise
    finally:
        errors = []

        def attempt(stage, action):
            try:
                action()
            except BaseException as exc:
                errors.append((stage, exc))

        def reap():
            if process.pid is not None:
                if process.is_alive():
                    process.kill()
                process.join(2)
                emit(dict(event="joined", exitcode=process.exitcode))
                if process.exitcode is None:
                    raise TimeoutError("worker still live, retain slot")
            process.close()

        def terminal():
            latched = host.error
            try:
                host.finish()
            except ValueError as exc:
                # HostProbe rethrows its original stop even after a valid final pair.
                if failure is None or host.terminal_error is not None or str(exc) != latched:
                    raise
                emit(dict(event="terminal_after_stop", swap_bytes=host.swap_bytes,
                          flagged=host.flagged))

        attempt("worker", reap)
        attempt("child", child.close)
        attempt("parent", parent.close)
        if not shared:
            attempt("terminal", terminal)
        for stage, exc in errors:
            emit(dict(event="cleanup_failed", stage=stage, error=type(exc).__name__, reason=str(exc)))
        if failure is not None:
            emit(dict(event="stop", error=type(failure).__name__, reason=str(failure)))
        elif errors:
            raise errors[0][1]
    if not shared:
        emit(dict(event="memory", swap_bytes=host.swap_bytes, flagged=host.flagged))


def measure(models, library, artifact, controls, emit):
    deadline = time.monotonic_ns() + LIMIT_NS
    host = HostProbe(library.parent / "host", Monitor("memory", deadline))
    left, right = socket.socketpair()
    parent, child = ObservedChannel(left, host), Channel(right)
    process = multiprocessing.get_context("spawn").Process(
        target=diagnose.probe, args=(child, models, library, artifact, controls, CONTEXT))
    run_worker(process, parent, child, host, emit, deadline / 1e9)


if __name__ == "__main__":
    diagnose.main(PROTOCOL, measure, CONTEXT)
