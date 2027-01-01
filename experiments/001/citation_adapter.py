"""Collect one raw Study 001 episode using an injected backend."""

from dataclasses import asdict
import signal
import subprocess
import time

import citation
import pilot


class EpisodeDeadline(TimeoutError):
    """The registered episode alarm expired, rather than a backend I/O timeout."""


def expire(*_):
    raise EpisodeDeadline


class CheckedBackend:
    def __init__(self, backend):
        self.backend = backend

    def generate(self, messages, remaining):
        reply, tokens, stop = self.backend.generate(messages, remaining)
        if not isinstance(reply, str) or type(tokens) is not int or not 0 <= tokens <= remaining:
            raise ValueError("invalid backend reply or completion token count")
        return reply, tokens, stop


def run_episode(engine: pilot.Backend, job: citation.Job):
    """Collect the raw terminal answer or the pilot's forced-stop outcome.

    Use from the runner's main thread, which owns the process episode alarm.
    Infrastructure errors propagate to the caller.
    """
    row = pilot.new_row("citation", job.family, job.world)
    reply = None

    def capture(_row, answer):
        nonlocal reply
        reply = answer
        row["failure"] = ""

    args = citation.command("tools", job.family, job.world)
    start = time.monotonic()
    previous_handler = signal.signal(signal.SIGALRM, expire)
    signal.alarm(60)
    try:
        with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as tool:
            try:
                pilot.episode(CheckedBackend(engine), row, job.prompt, tool, grade=capture)
            except pilot.ContextLimit:
                row["failure"] = "context"
        if tool.returncode:
            raise subprocess.CalledProcessError(tool.returncode, args)
    except EpisodeDeadline:
        row.update(failure="timeout", tokens=None)
        reply = None
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)

    return {
        **asdict(job),
        "reply": reply,
        **{key: row[key] for key in ("failure", "calls", "repeats", "errors", "tokens")},
        "ms": round(1000 * (time.monotonic() - start)),
    }
