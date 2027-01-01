"""Expand the frozen E01 replay or validate two completed execution records."""

import argparse
import hashlib
import json
from pathlib import Path


MANIFEST = Path(__file__).with_name("replay.json")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("ascii")).hexdigest()


def expected(manifest):
    workloads = {}
    for name, spec in manifest["workloads"].items():
        state = spec["seed"]
        count, width = spec["tokens"], spec["batch_width"]
        batches = []
        for start in range(0, count, width):
            end = min(start + width, count)
            tokens = []
            for position in range(start, end):
                state = (1664525 * state + 1013904223) % (1 << 32)
                tokens.append({
                    "id": (state >> 16) % 32768,
                    "position": position,
                    "sequence": 0,
                    "logits": position == end - 1,
                })
            batches.append({"depth_before": start, "depth_after": end, "tokens": tokens})
        workloads[name] = {
            "context": spec["context"],
            "batches": batches,
            "termination": "fixed_count",
        }
    return {
        "version": manifest["version"],
        "model": manifest["model"],
        "effective": manifest["effective"],
        "workloads": workloads,
    }


def control_settings(manifest):
    control = manifest["llama_cpp"]
    return {
        "engine": "llama.cpp",
        "build": control["build"],
        "revision": control["revision"],
        "workloads": {
            name: {
                "n_threads": control["threads"],
                "n_threads_batch": control["threads"],
                "n_batch": spec["n_batch"],
                "n_ubatch": spec["n_ubatch"],
            }
            for name, spec in manifest["workloads"].items()
        },
    }


def require_match(want, got, field):
    if type(want) is not type(got):
        raise ValueError(f"{field}: unexpected type")
    if isinstance(want, dict):
        if want.keys() != got.keys():
            difference = sorted(want.keys() ^ got.keys())
            raise ValueError(f"{field}: missing or unexpected fields {difference}")
        for key in want:
            require_match(want[key], got[key], f"{field}.{key}")
    elif isinstance(want, list):
        if len(want) != len(got):
            raise ValueError(f"{field}: expected {len(want)} items, got {len(got)}")
        for index, (left, right) in enumerate(zip(want, got)):
            require_match(left, right, f"{field}[{index}]")
    elif want != got:
        raise ValueError(f"{field}: expected {want!r}, got {got!r}")


def summary(record):
    result = {}
    for name, work in record["workloads"].items():
        batches = work["batches"]
        tokens = [token for batch in batches for token in batch["tokens"]]
        result[name] = {
            "sha256": digest(work),
            "batches": len(batches),
            "tokens": len(tokens),
            "logits": sum(token["logits"] for token in tokens),
            "depth_before": batches[0]["depth_before"],
            "depth_after": batches[-1]["depth_after"],
        }
    return result


def read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate field {key!r}")
            result[key] = value
        return result

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("expand")
    commands.add_parser("summary")
    check = commands.add_parser("check")
    check.add_argument("first", type=Path)
    check.add_argument("second", type=Path)
    args = parser.parse_args()
    try:
        manifest = read_json(MANIFEST)
        record = expected(manifest)
        if args.command == "expand":
            print(canonical({**record, "control": control_settings(manifest)}))
            return
        if args.command == "check":
            for path in (args.first, args.second):
                observed = read_json(path)
                if not isinstance(observed, dict) or "control" not in observed:
                    raise ValueError(f"{path}.control: missing control settings")
                require_match(control_settings(manifest), observed.pop("control"), f"{path}.control")
                require_match(record, observed, str(path))
        print(canonical(summary(record)))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
