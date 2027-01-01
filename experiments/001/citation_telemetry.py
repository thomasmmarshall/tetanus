"""Provenance and local swap telemetry for the Study 001 citation protocol."""
from contextlib import contextmanager
from dataclasses import dataclass
import re
import subprocess
import sys


MODEL_ENTRY = (
    "qwen3-4b",
    "unsloth/Qwen3-4B-Instruct-2507-GGUF",
    "a06e946bb6b655725eafa393f4a9745d460374c9",
    "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
    "2497281120",
    "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597",
)
SETTINGS = dict(context=4096, slots=1, temperature=0, seed=42, max_tokens=256,
                max_calls=24, deadline_seconds=60, thinking=False,
                cache_ram=0, schedule_seed=44, episodes=56)


def verify_manifest(write_event):
    """Build a pilot.server observer that checks and records the verified lock row."""
    def verified(entry):
        if entry != MODEL_ENTRY:
            raise ValueError("verified manifest entry differs from the citation registration")
        name, repository, revision, filename, size, sha256 = entry
        write_event(dict(event="manifest_verified", model=name, repository=repository,
                         revision=revision, filename=filename, size_bytes=int(size), sha256=sha256))

    return verified


def record_provenance(write_event, *, runner_commit, hardware, os_version, build_flags,
                      backend_version, python_version, settings):
    """Validate declared execution controls and write a local provenance event."""
    if settings.keys() != SETTINGS.keys() or any(
        type(settings[key]) is not type(expected) or settings[key] != expected
        for key, expected in SETTINGS.items()
    ):
        raise ValueError("execution settings differ from the citation registration")
    if not re.fullmatch(r"[0-9a-f]{40}", runner_commit):
        raise ValueError("record the full runner commit SHA")
    details = dict(hardware=hardware, os_version=os_version, build_flags=build_flags,
                   backend_version=backend_version, python_version=python_version)
    if any(not isinstance(value, str) or not value.strip() for value in details.values()):
        raise ValueError("missing run provenance")
    write_event(dict(event="provenance", runner_commit=runner_commit, settings=dict(settings),
                     **details))


@dataclass(frozen=True)
class SwapSample:
    pages: int
    page_size: int


def read_swap():
    output = subprocess.check_output(["vm_stat"], text=True, timeout=5)
    sizes = re.findall(r"^Mach Virtual Memory Statistics: \(page size of ([0-9]+) bytes\)$",
                       output, re.MULTILINE)
    counters = re.findall(r"^Swapouts:[ \t]+([0-9]+)\.[ \t]*$", output, re.MULTILINE)
    if len(sizes) != 1 or len(counters) != 1 or int(sizes[0]) <= 0:
        raise ValueError("missing or invalid vm_stat swap counter or page size")
    return SwapSample(int(counters[0]), int(sizes[0]))


@contextmanager
def _swap_window(scope, write_event, sample, row=None, episode=None):
    before = after = None
    error = None
    fields = {}
    try:
        before = sample()
        yield
    except BaseException as exc:
        error = exc
        raise
    finally:
        telemetry_error = None
        try:
            if before is not None:
                after = sample()
                if after.page_size != before.page_size or after.pages < before.pages:
                    raise ValueError("system swap counter decreased or page size changed")
                delta = after.pages - before.pages
                fields.update(swap_pages=delta, swap_increased=delta > 0)
        except Exception as exc:
            telemetry_error = exc
        event = dict(event="swap", scope=scope, before_pages=before.pages if before else None,
                     after_pages=after.pages if after else None,
                     page_size_bytes=before.page_size if before else None,
                     status="aborted" if error or telemetry_error else "completed",
                     **fields)
        if episode is not None:
            event["episode"] = episode
        if error is not None:
            event["error_type"] = type(error).__name__
        if telemetry_error is not None:
            event["telemetry_error"] = str(telemetry_error)
        try:
            write_event(event)
        except Exception as exc:
            if error is None and telemetry_error is None:
                raise
            print(f"Could not write {scope} swap event: {exc}", file=sys.stderr)
        if error is None:
            if telemetry_error is not None:
                raise telemetry_error
            if row is not None:
                row.update(fields)


def process_swap(write_event, *, sample=read_swap):
    """Open before model verification and close after the server exits."""
    return _swap_window("process", write_event, sample)


def episode_swap(row, write_event, *, sample=read_swap):
    """Record an episode and attach the swap fields only after successful logging."""
    episode = {key: row[key] for key in ("family", "world", "guide", "worksheet")}
    return _swap_window("episode", write_event, sample, row, episode)
