"""Collect one raw Study 001 episode using an injected backend."""

from dataclasses import asdict
import signal
import subprocess
import time

import citation
import pilot

DEADLINE_SECONDS = 60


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
    signal.alarm(DEADLINE_SECONDS)
    tool = None
    try:
        tool = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            pilot.episode(CheckedBackend(engine), row, job.prompt, tool, grade=capture)
        except pilot.ContextLimit:
            row["failure"] = "context"
        tool.stdin.close()
        if tool.wait():
            raise subprocess.CalledProcessError(tool.returncode, args)
    except EpisodeDeadline:
        if tool is not None:
            tool.kill()
            status = tool.wait()
            if status not in (0, -signal.SIGKILL):
                raise subprocess.CalledProcessError(status, args)
        row.update(failure="timeout", tokens=None)
        reply = None
    except BaseException:
        if tool is not None:
            tool.kill()
            tool.wait()
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)
        if tool is not None:
            tool.stdin.close()
            tool.stdout.close()

    return {
        **asdict(job),
        "reply": reply,
        **{key: row[key] for key in ("failure", "calls", "repeats", "errors", "tokens")},
        "ms": round(1000 * (time.monotonic() - start)),
    }
