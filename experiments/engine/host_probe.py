"""Synchronous macOS host telemetry for one supervised job. No worker ownership."""

import json
from pathlib import Path
import re
import subprocess
import time

SECOND = 1_000_000_000
VM = ("/usr/bin/vm_stat",)
PRESSURE = ("/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level")


def _capture(prefix, command, deadline):
    path = Path(str(prefix) + ".stdout")
    with path.open("xb") as out, Path(str(prefix) + ".stderr").open("xb") as err:
        remaining = deadline - time.monotonic_ns()
        if remaining <= 0:
            raise ValueError("host probe deadline reached")
        try:
            subprocess.run(command, stdout=out, stderr=err, check=True, timeout=remaining / SECOND)
        except subprocess.SubprocessError as exc:
            raise ValueError(f"host probe command failed: {exc}") from exc
    return path.read_bytes()


def _counter(raw):
    sizes = re.findall(rb"^Mach Virtual Memory Statistics: \(page size of ([0-9]+) bytes\)$", raw, re.M)
    pages = re.findall(rb"^Swapouts:[ \t]+([0-9]+)\.[ \t]*$", raw, re.M)
    if len(sizes) != 1 or len(pages) != 1:
        raise ValueError("missing or ambiguous vm_stat counter")
    size, count = int(sizes[0]), int(pages[0])
    if not 0 < size < 2**64 or size & (size - 1) or count >= 2**64:
        raise ValueError("invalid vm_stat counter")
    return size, count


class HostProbe:
    """Call start before launch and finish after worker teardown, even on abort."""

    def __init__(self, directory: Path, monitor):
        self.directory = directory
        self.monitor = monitor
        self.page_bytes = None
        self.swap_bytes = 0
        self.error = None
        self.terminal_error = None
        self._baseline = None
        self._next = 0
        self._count = 0
        self._active = False

    @property
    def flagged(self):
        return self.swap_bytes > 0

    def start(self):
        if self._count:
            raise ValueError("probe already started")
        self.directory.mkdir(mode=0o700)
        self._active = True
        self._sample("start")

    def _require_active(self):
        if not self._active or self.error is not None:
            raise ValueError(self.error or "inactive host probe")

    def poll(self):
        self._require_active()
        now = time.monotonic_ns()
        try:
            self.monitor.check_time(now)
        except (ValueError, OSError) as exc:
            self.error = str(exc)
            self._status(False)
            raise
        if now >= self._next:
            self._sample("poll")

    def sample(self):
        self._require_active()
        self._sample("forced")

    def finish(self):
        if not self._active:
            raise ValueError("inactive host probe")
        self._active = False
        self._sample("finish")
        if self.error is not None:
            raise ValueError(self.error)

    def _status(self, terminal):
        status = dict(samples=self._count, terminal=terminal, error=self.error,
                      terminal_error=self.terminal_error,
                      page_bytes=self.page_bytes, swap_bytes=self.swap_bytes, flagged=self.flagged)
        temporary = self.directory / "status.tmp"
        temporary.write_text(json.dumps(status) + "\n")
        temporary.replace(self.directory / "status.json")

    def _sample(self, edge):
        started = time.monotonic_ns()
        self._next = started + SECOND
        deadline = started + 2 * SECOND
        self._count += 1
        label = f"{self._count:06d}-{edge}"
        record = dict(edge=edge, started_ns=started)
        try:
            self._pair(label, record, deadline)
        except BaseException as exc:
            record["error"] = str(exc) or type(exc).__name__
            self.error = self.error or record["error"]
            if edge == "finish":
                self.terminal_error = record["error"]
            raise
        finally:
            record.update(swap_bytes=self.swap_bytes, flagged=self.flagged)
            try:
                (self.directory / (label + ".json")).write_text(json.dumps(record) + "\n")
                self._status(edge == "finish")
            except OSError as exc:
                self.error = self.error or str(exc)
                raise

    def _pair(self, label, record, deadline):
        vm = _capture(self.directory / (label + "-vm"), VM, deadline)
        size, pages = _counter(vm)
        record.update(page_bytes=size, swapouts_pages=pages)
        # A stop can latch before observe returns its cumulative count.
        # Preserve positive evidence even on a pressure failure or reset.
        if record["edge"] == "start":
            self.page_bytes, self._baseline = size, pages
        if size == self.page_bytes:
            self.swap_bytes = max(self.swap_bytes, (pages - self._baseline) * size)
        raw = _capture(self.directory / (label + "-pressure"), PRESSURE, deadline)
        if not re.fullmatch(rb"[124]\n?", raw):
            raise ValueError("invalid sysctl pressure output")
        level = int(raw)
        completed = time.monotonic_ns()
        record.update(completed_ns=completed, pressure_level=level)
        if completed >= deadline:
            raise ValueError("host probe deadline reached")
        if self.error is not None:
            # The terminal pair is evidence only. Never refeed a latched monitor.
            return
        cumulative = self.monitor.observe(completed, size, pages, level)
        if cumulative != self.swap_bytes:
            raise ValueError("inconsistent cumulative swap counter")
