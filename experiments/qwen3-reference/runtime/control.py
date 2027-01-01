"""Descriptive, text-free comparison against the pinned llama.cpp CPU runtime."""
import argparse
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess as sp
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
VOCAB = 151936
FIXTURES = {"calibration": [0, 42, 42], "held-out": [151935, 271, 0, 271]}


def verify(stream):
    entries = (ROOT / "experiments/baseline-models.lock").read_text().splitlines()
    [entry] = [s.split() for s in entries if s.startswith("qwen3-1.7b ")]
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(block)
    stream.seek(0)
    if os.fstat(stream.fileno()).st_size != int(entry[4]) or h.hexdigest() != entry[5]:
        raise ValueError("GGUF does not match the pinned qwen3-1.7b manifest")
    return h.hexdigest()


def swap():
    return int(re.search(r"Swapouts:\s+(\d+)", sp.check_output(["vm_stat"], text=True))[1])


def rows(raw, count, width=VOCAB):
    layout = struct.Struct(f"={width}f")
    if len(raw) != count * layout.size:
        raise ValueError("incorrect runtime output size")
    result = list(layout.iter_unpack(raw))
    if not all(math.isfinite(x) for row in result for x in row):
        raise ValueError("non-finite runtime output")
    return result


def metrics(control, candidate):
    if len(candidate) != len(control) or not all(math.isfinite(v) for v in candidate):
        raise ValueError("invalid candidate row")
    rank = lambda row: heapq.nlargest(5, range(len(row)), key=row.__getitem__)
    a, b = rank(control), rank(candidate)
    errors = [abs(x-y) for x, y in zip(control, candidate)]
    return dict(max_abs=max(errors), rms=math.sqrt(math.fsum(d*d for d in errors)/len(errors)),
                top1_match=a[0] == b[0], top5_overlap=len(set(a) & set(b)),
                control_margin=control[a[0]] - control[a[1]])


def capture(directory):
    model = Path(os.getenv("TETANUS_MODELS_DIR", ROOT / "models")) / "qwen3-1.7b.gguf"
    directory.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as work:
        exe = Path(work) / "probe"
        for package, version in [("llama", "1.2.0"), ("ggml", "1.4.0")]:
            sp.run(["pkg-config", "--exact-version=" + version, package], check=True)
        flags = shlex.split(sp.check_output(["pkg-config", "--cflags", "--libs", "llama", "ggml"], text=True))
        sp.run(["clang", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                HERE / "probe.c", *flags, "-o", exe], check=True)
        for name, tokens in FIXTURES.items():
            for mode in ("full", "step"):
                with model.open("rb", buffering=0) as stream:
                    digest = verify(stream)
                    before = swap()
                    try:
                        raw = sp.check_output([exe, mode, *map(str, tokens)], stdin=stream)
                    finally:
                        delta = swap() - before
                        print(name, mode, "swap_pages", delta, "INCREASE" if delta > 0 else "",
                              file=sys.stderr, flush=True)
                rows(raw, len(tokens))
                path = directory / f"{name}-{mode}.bin"
                path.write_bytes(raw)
                path.with_suffix(".json").write_text(json.dumps(identity(tokens, mode, raw)))
                print(json.dumps(dict(fixture=name, mode=mode, tokens=tokens, sha256=digest,
                                      swap_pages=delta)), flush=True)


def identity(tokens, mode, raw):
    return dict(tokens=tokens, mode=mode, byteorder=sys.byteorder,
                digest=hashlib.sha256(raw).hexdigest())


def read_capture(path, tokens, mode):
    raw = path.read_bytes()
    if json.loads(path.with_suffix(".json").read_text()) != identity(tokens, mode, raw):
        raise ValueError("runtime capture does not match its metadata")
    return rows(raw, len(tokens))


def compare(directory, rust):
    for name, tokens in FIXTURES.items():
        trace = json.loads((rust / f"rust-{name}.json").read_text())
        if trace["tokens"] != tokens or len(trace["logits"]) != len(tokens):
            raise ValueError("unexpected Rust trace tokens or row count")
        full, step = [read_capture(directory / f"{name}-{m}.bin", tokens, m)
                      for m in ("full", "step")]
        for pos, ref in enumerate(full):
            for tag, row in [("step", step[pos]), ("rust", trace["logits"][pos])]:
                yield dict(fixture=name, position=pos, candidate=tag, **metrics(ref, row))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--compare", type=Path, metavar="RUST_TRACE_DIR")
    args = parser.parse_args()
    if args.compare:
        print(json.dumps(list(compare(args.directory, args.compare)), allow_nan=False, indent=2))
    else:
        capture(args.directory)
