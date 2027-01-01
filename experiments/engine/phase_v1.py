"""Validate a complete phase-v1 memory telemetry receipt offline."""

import json
import re


U64_MAX = (1 << 64) - 1
SCHEDULES = ((3,), (1, 1, 1), (1, 2), (2, 1))
ROLLOUT = ((1, 1, 1),)
HEADER_KEYS = {"schema", "commit", "pid", "registry_id", "page_bytes", "schedules", "pool"}
UNSIGNED_ROW_KEYS = {
    "seq", "begin_ns", "end_ns", "phys_footprint_bytes",
    "lifetime_max_phys_footprint_bytes", "pressure_level", "swapouts_pages",
    "metal_current_allocated_bytes",
}
ROW_KEYS = UNSIGNED_ROW_KEYS | {"schedule", "chunk_end", "phase"}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _unsigned_integer(token):
    if token.startswith("-"):
        raise ValueError("signed JSON integer")
    return int(token)


def _invalid_constant(_value):
    raise ValueError("non-finite JSON constant")


def _record(line, number, keys):
    try:
        value = json.loads(
            line,
            object_pairs_hook=_unique_object,
            parse_int=_unsigned_integer,
            parse_constant=_invalid_constant,
        )
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"line {number}: invalid JSON record") from exc
    if not isinstance(value, dict) or value.keys() != keys:
        raise ValueError(f"line {number}: unexpected record fields")
    return value


def _uint(value):
    return type(value) is int and 0 <= value <= U64_MAX


def _schedules_match(value, expected):
    return (
        isinstance(value, list)
        and all(isinstance(chunk_sizes, list) for chunk_sizes in value)
        and all(_uint(size) for chunk_sizes in value for size in chunk_sizes)
        and tuple(map(tuple, value)) == expected
    )


def _expected_phases(pool, schedules):
    yield "baseline", None, None
    yield "verified_source", None, None
    for schedule, chunks in enumerate(schedules):
        yield "uploaded", schedule, None
        chunk_end = 0
        for chunk_size in chunks:
            chunk_end += chunk_size
            yield "completed", schedule, chunk_end
        yield "released", schedule, None
        if pool:
            yield "drained", schedule, None
        yield "serialized", schedule, None
    yield "final", None, None


def validate(raw: bytes):
    """Return the header and ordered rows, or raise ValueError.

    This validates the complete stream structure and types. Decisions about
    pressure and swap increases belong to the caller.
    """
    return _validate(raw, "phase-v1", SCHEDULES)


def validate_rollout(raw: bytes):
    """Validate only the single three-step rollout without a pool."""
    return _validate(raw, "phase-rollout-v1", ROLLOUT)


def _validate(raw, schema, schedules):
    if not raw.endswith(b"\n") or b"\r" in raw:
        raise ValueError("phase receipt requires LF framing and a final LF")
    lines = raw.decode("utf-8").split("\n")[:-1]
    header = _record(lines[0], 1, HEADER_KEYS)
    if (
        header["schema"] != schema
        or not isinstance(header["commit"], str)
        or re.fullmatch(r"[0-9a-f]{40}", header["commit"]) is None
        or any(
            not _uint(header[key]) or header[key] == 0
            for key in ("pid", "registry_id", "page_bytes")
        )
        or not _schedules_match(header["schedules"], schedules)
        or type(header["pool"]) is not bool
        or (schema == "phase-rollout-v1" and header["pool"])
    ):
        raise ValueError("line 1: invalid phase header")

    expected = list(_expected_phases(header["pool"], schedules))
    if len(lines) != len(expected) + 1:
        raise ValueError("unexpected phase row count")

    rows = []
    previous_end = previous_peak = previous_swapouts = 0
    for seq, (line, phase) in enumerate(zip(lines[1:], expected)):
        number = seq + 2
        row = _record(line, number, ROW_KEYS)
        if any(not _uint(row[key]) for key in UNSIGNED_ROW_KEYS):
            raise ValueError(f"line {number}: expected unsigned integer fields")
        if row["pressure_level"] not in (1, 2, 4):
            raise ValueError(f"line {number}: invalid pressure level")
        if row["seq"] != seq or not previous_end <= row["begin_ns"] <= row["end_ns"]:
            raise ValueError(f"line {number}: invalid sequence or timestamps")
        peak = row["lifetime_max_phys_footprint_bytes"]
        swapouts = row["swapouts_pages"]
        if peak < max(previous_peak, row["phys_footprint_bytes"]) or swapouts < previous_swapouts:
            raise ValueError(f"line {number}: inconsistent footprint or swap counter")
        indices = row["schedule"], row["chunk_end"]
        if (
            any(value is not None and not _uint(value) for value in indices)
            or (row["phase"], *indices) != phase
        ):
            raise ValueError(f"line {number}: expected phase {phase}")
        rows.append(row)
        previous_end = row["end_ns"]
        previous_peak = peak
        previous_swapouts = swapouts
    return header, rows
