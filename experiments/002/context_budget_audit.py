"""Check the aggregate-only Study 002 context inventory against its registration."""

import argparse
import hashlib
import json
from pathlib import Path


CONTEXT = 2048
RESERVES = {"instruct": 16, "thinking-128": 145, "thinking-512": 529}
CANDIDATES = (1024, 1536)


def count(value, minimum, maximum):
    return type(value) is int and minimum <= value <= maximum


def audit(inventory):
    if not isinstance(inventory, dict) or inventory.get("event") != "inventory":
        raise ValueError("expected inventory event")
    arms = inventory.get("arms")
    if (not count(inventory.get("cells"), 324, 324)
            or not isinstance(arms, dict) or arms.keys() != RESERVES.keys()):
        raise ValueError("expected all three registered arms and 324 cells")

    headroom = {}
    for arm, reserve in RESERVES.items():
        row = arms[arm]
        if not isinstance(row, dict) or not count(row.get("cells"), 108, 108):
            raise ValueError(f"{arm}: expected 108 cells")
        prompt = row.get("max_prompt")
        required = row.get("max_required")
        if (type(prompt) is not int or prompt <= 0
                or type(required) is not int or required != prompt + reserve):
            raise ValueError(f"{arm}: maximum required count disagrees with the registered reserve")
        over = row.get("over")
        if not isinstance(over, dict) or over.keys() != {str(cap) for cap in CANDIDATES}:
            raise ValueError(f"{arm}: missing reduced-context counts")
        previous = 108
        for cap in CANDIDATES:
            above = over[str(cap)]
            if not count(above, int(required > cap), previous) or (required <= cap and above):
                raise ValueError(f"{arm}: impossible count above {cap}")
            previous = above
        headroom[arm] = CONTEXT - required
    return headroom


def cross_check(inventory, histograms, digest):
    margins = audit(inventory)
    canonical = json.dumps(histograms, sort_keys=True, separators=(",", ":"))
    if hashlib.sha256(canonical.encode("utf-8")).hexdigest() != digest:
        raise ValueError("prompt histogram digest mismatch")
    if not isinstance(histograms, dict) or histograms.keys() != RESERVES.keys():
        raise ValueError("expected a histogram for each registered arm")
    for arm, reserve in RESERVES.items():
        bins = histograms[arm]
        if not isinstance(bins, dict) or not bins:
            raise ValueError(f"{arm}: missing prompt lengths")
        lengths = {}
        for length, frequency in bins.items():
            if (not length.isascii() or not length.isdecimal() or length.startswith("0")
                    or not count(frequency, 1, 108)):
                raise ValueError(f"{arm}: invalid prompt length or frequency")
            lengths[int(length)] = frequency
        if sum(lengths.values()) != 108:
            raise ValueError(f"{arm}: histogram must cover exactly 108 cells")
        summary = inventory["arms"][arm]
        if max(lengths) != summary["max_prompt"]:
            raise ValueError(f"{arm}: histogram maximum differs from inventory")
        for cap in CANDIDATES:
            over = sum(frequency for length, frequency in lengths.items() if length + reserve > cap)
            if over != summary["over"][str(cap)]:
                raise ValueError(f"{arm}: histogram count above {cap} differs from inventory")
    return margins


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("histograms", type=Path)
    parser.add_argument("digest")
    args = parser.parse_args()
    try:
        margins = cross_check(
            json.loads(args.inventory.read_text(encoding="utf-8"), object_pairs_hook=unique_keys),
            json.loads(args.histograms.read_text(encoding="utf-8"), object_pairs_hook=unique_keys),
            args.digest,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps({"headroom": margins, "fits": min(margins.values()) >= 0}))
    return int(min(margins.values()) < 0)


if __name__ == "__main__":
    raise SystemExit(main())
