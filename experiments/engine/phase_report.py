"""Reduce an offline phase-v1 receipt against independently supplied pins."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import phase_v1


class IdentityMismatch(ValueError):
    """A valid receipt differs from at least one external pin."""


class CompletionMismatch(ValueError):
    """A complete receipt contains a critical-pressure stop boundary."""


def reduce_receipt(raw, *, commit, pid, registry_id, page_bytes, pool, schema="phase-v1"):
    if schema == "phase-v1":
        header, rows = phase_v1.validate(raw)
    elif schema == "phase-rollout-v1":
        header, rows = phase_v1.validate_rollout(raw)
    else:
        raise ValueError("unsupported receipt schema")
    expected = dict(commit=commit, pid=pid, page_bytes=page_bytes, pool=pool)
    if registry_id != "receipt-only":
        expected["registry_id"] = registry_id
    if any(header[key] != value for key, value in expected.items()):
        raise IdentityMismatch
    if any(row["pressure_level"] == 4 for row in rows):
        raise CompletionMismatch
    previous = uploaded = None
    baseline = rows[0]["swapouts_pages"]
    schedule_start = rows[1]["swapouts_pages"]
    baseline_to_verified = (schedule_start - baseline) * page_bytes
    schedule_swap_bytes = []
    samples = []
    for row in rows:
        if row["phase"] == "uploaded":
            uploaded = row
        elif row["schedule"] is None:
            uploaded = None
        swapouts = row["swapouts_pages"]
        if row["phase"] == "serialized":
            schedule_swap_bytes.append((swapouts - schedule_start) * page_bytes)
            schedule_start = swapouts

        def delta(key, reference):
            return None if reference is None else row[key] - reference[key]

        peak_growth = delta("lifetime_max_phys_footprint_bytes", previous)
        swap_growth = delta("swapouts_pages", previous)
        samples.append({
            **row,
            "footprint_change_from_previous_bytes": delta("phys_footprint_bytes", previous),
            "footprint_change_from_uploaded_bytes": delta("phys_footprint_bytes", uploaded),
            "metal_change_from_previous_bytes": delta("metal_current_allocated_bytes", previous),
            "metal_change_from_uploaded_bytes": delta("metal_current_allocated_bytes", uploaded),
            "new_lifetime_high": None if peak_growth is None else peak_growth > 0,
            "swap_change_from_baseline_bytes": (swapouts - baseline) * page_bytes,
            "swap_change_from_previous_bytes": None if swap_growth is None else swap_growth * page_bytes,
            "inter_sample_gap_ns": None if previous is None else row["begin_ns"] - previous["end_ns"],
        })
        previous = row

    final = rows[-1]["swapouts_pages"]
    serialized_to_final = (final - schedule_start) * page_bytes
    total_swap_bytes = (final - baseline) * page_bytes
    if baseline_to_verified + sum(schedule_swap_bytes) + serialized_to_final != total_swap_bytes:
        raise ValueError("swap segments do not reconcile")
    return {
        "classification": "complete",
        "header": header,
        "identity": {
            "matched_fields": list(expected),
            "registry_id": "matched" if "registry_id" in expected else "receipt-only",
        },
        "rows": samples,
        "swap_bytes": {
            "baseline_to_verified_source": baseline_to_verified,
            "by_schedule": schedule_swap_bytes,
            "last_serialized_to_final": serialized_to_final,
            "total": total_swap_bytes,
        },
    }


@dataclass(frozen=True)
class WorkerEvidence:
    """Independent executable and successful-join evidence from the supervisor."""

    pid: int
    selector: str
    trace_arm: str
    launch_ns: int
    join_ns: int
    exit_status: int


def audit_pair(all_raw, last_raw, *, commit, page_bytes, all_worker, last_worker,
               host_start_pages, host_end_pages, status):
    """Audit completed All then Last receipts using a common supervisor clock."""
    if status != "completed":
        raise CompletionMismatch("paired supervision did not complete")
    unsigned = (
        page_bytes, host_start_pages, host_end_pages,
        all_worker.pid, all_worker.launch_ns, all_worker.join_ns, all_worker.exit_status,
        last_worker.pid, last_worker.launch_ns, last_worker.join_ns, last_worker.exit_status,
    )
    if any(type(value) is not int or not 0 <= value <= phase_v1.U64_MAX for value in unsigned):
        raise ValueError("expected unsigned integer supervisor evidence")
    if not page_bytes or not all_worker.pid or not last_worker.pid or all_worker.pid == last_worker.pid:
        raise IdentityMismatch("invalid page size or executable PIDs")
    if not all_worker.launch_ns < all_worker.join_ns <= last_worker.launch_ns < last_worker.join_ns:
        raise CompletionMismatch("invalid supervisor launch/join order")
    if all_worker.exit_status or last_worker.exit_status:
        raise CompletionMismatch("worker did not exit successfully")

    workers = {}
    for arm, raw, evidence in (("all", all_raw, all_worker), ("last", last_raw, last_worker)):
        if (evidence.selector != f"inspect::joined_zero::observed_projection_{arm}"
                or evidence.trace_arm != arm):
            raise IdentityMismatch("selector or trace arm disagrees with pair order")
        workers[arm] = reduce_receipt(
            raw, commit=commit, pid=evidence.pid, registry_id="receipt-only",
            page_bytes=page_bytes, pool=False, schema="phase-v1",
        )

    all_rows, last_rows = (workers[arm]["rows"] for arm in ("all", "last"))
    edges = (
        host_start_pages, all_rows[0]["swapouts_pages"], all_rows[-1]["swapouts_pages"],
        last_rows[0]["swapouts_pages"], last_rows[-1]["swapouts_pages"], host_end_pages,
    )
    if any(after < before for before, after in zip(edges, edges[1:])):
        raise ValueError("paired swap counter moved backward")
    segments = dict(zip(
        ("setup", "all", "gap", "last", "teardown"),
        ((after - before) * page_bytes for before, after in zip(edges, edges[1:])),
    ))
    total = (host_end_pages - host_start_pages) * page_bytes
    if (sum(segments.values()) != total
            or any(workers[arm]["swap_bytes"]["total"] != segments[arm] for arm in workers)):
        raise ValueError("paired swap segments do not reconcile")
    return {
        "classification": "complete",
        "workers": workers,
        "host_swapouts_pages": {"start": host_start_pages, "end": host_end_pages},
        "swap_bytes": {**segments, "total": total},
        "supervisor_gap_ns": last_worker.launch_ns - all_worker.join_ns,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--schema", choices=("phase-v1", "phase-rollout-v1"), default="phase-v1")
    parser.add_argument("--commit", required=True)
    parser.add_argument("--pid", required=True, type=int)
    parser.add_argument("--registry-id", required=True)
    parser.add_argument("--page-bytes", required=True, type=int)
    parser.add_argument("--pool", required=True, choices=("false", "true"))
    parser.add_argument("--status", required=True, choices=("completed", "stopped"))
    args = parser.parse_args(argv)
    if args.status == "stopped":
        result = {"classification": "stopped"}
    else:
        try:
            registry_id = args.registry_id
            if registry_id != "receipt-only":
                registry_id = int(registry_id)
            result = reduce_receipt(
                args.receipt.read_bytes(), schema=args.schema, commit=args.commit, pid=args.pid,
                registry_id=registry_id, page_bytes=args.page_bytes, pool=args.pool == "true",
            )
        except IdentityMismatch:
            result = {"classification": "identity-mismatch"}
        except CompletionMismatch:
            result = {"classification": "completion-mismatch"}
        except (OSError, ValueError):
            result = {"classification": "invalid-receipt"}
    print(json.dumps(result, allow_nan=False))
    return 0 if result["classification"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
