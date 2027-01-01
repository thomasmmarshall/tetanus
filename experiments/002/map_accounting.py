"""Offline counters for one snapshot of known file-backed views."""

from collections import Counter, defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class View:
    id: str
    owner: str
    backing: str
    start: int
    end: int


def account(sizes, views, *, page_size, independent_copy_bytes=0):
    if (
        type(page_size) is not int or page_size <= 0
        or type(independent_copy_bytes) is not int or independent_copy_bytes < 0
        or any(not key or type(size) is not int or size <= 0 for key, size in sizes.items())
    ):
        raise ValueError("invalid snapshot dimensions")
    events = defaultdict(lambda: defaultdict(Counter))
    pages = defaultdict(list)
    logical = Counter()
    logical_by_backing = Counter()
    ids = set()
    for view in views:
        if (
            not view.id or view.id in ids or not view.owner or view.backing not in sizes
            or type(view.start) is not int or type(view.end) is not int
            or not 0 <= view.start < view.end <= sizes[view.backing]
        ):
            raise ValueError("invalid or duplicate mapping view")
        ids.add(view.id)
        logical[view.owner] += view.end - view.start
        logical_by_backing[view.backing] += view.end - view.start
        events[view.backing][view.start][view.owner] += 1
        events[view.backing][view.end][view.owner] -= 1
        pages[view.backing].append(
            (view.start // page_size, (view.end + page_size - 1) // page_size)
        )

    per_backing = {}
    exclusive = Counter()
    for backing, size in sizes.items():
        active = Counter()
        unique = shared = previous = 0
        for offset, changes in sorted(events[backing].items()):
            width = offset - previous
            if active:
                unique += width
            if len(active) == 1:
                exclusive[next(iter(active))] += width
            if len(active) > 1:
                shared += width
            active.update(changes)
            active = +active
            previous = offset

        page_count = page_end = 0
        for start, end in sorted(pages[backing]):
            page_count += max(0, end - max(start, page_end))
            page_end = max(page_end, end)
        per_backing[backing] = {
            "logical_bytes": logical_by_backing[backing],
            "unique_bytes": unique,
            "duplicated_bytes": logical_by_backing[backing] - unique,
            "shared_bytes": shared,
            "uncovered_bytes": size - unique,
            "page_rounded_bytes": page_count * page_size,
        }

    logical_bytes = sum(logical.values())
    unique_bytes = sum(row["unique_bytes"] for row in per_backing.values())
    return {
        "logical_bytes": logical_bytes,
        "logical_by_owner": dict(logical),
        "unique_bytes": unique_bytes,
        "duplicated_bytes": logical_bytes - unique_bytes,
        "shared_bytes": sum(row["shared_bytes"] for row in per_backing.values()),
        "exclusive_by_owner": {owner: exclusive[owner] for owner in logical},
        "independent_copy_bytes": independent_copy_bytes,
        "backings": per_backing,
    }


def rounded_mib_bounds(hundredths):
    """Conservative integer-byte bounds for a nonnegative two-decimal MiB display."""
    if type(hundredths) is not int or hundredths < 0:
        raise ValueError("invalid MiB display")
    lower = max(0, (2 * hundredths - 1) * (1 << 20))
    upper = (2 * hundredths + 1) * (1 << 20)
    return (lower + 199) // 200, upper // 200


def two_union_bounds(left, right, size):
    """Bounds given two internally deduplicated subsets of the same backing."""
    if not (0 <= left[0] <= left[1] <= size and 0 <= right[0] <= right[1] <= size):
        raise ValueError("invalid subset bounds")
    return {
        "intersection": (max(0, left[0] + right[0] - size), min(left[1], right[1])),
        "union": (max(left[0], right[0]), min(size, left[1] + right[1])),
    }
