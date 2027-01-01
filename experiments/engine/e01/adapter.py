"""Collect local E01 llama.cpp receipts on the reserved physical Mac."""

import argparse
import hashlib
import os
import re
import selectors
import shlex
import time
import subprocess as sp
import sys
import tempfile
from pathlib import Path

from check_replay import MANIFEST, canonical, control_settings, expected, read_json, require_match


def placement(model_log, context_log):
    layers = re.findall(r"^load_tensors: layer\s+(\d+) assigned to device (\S+),", model_log, re.M)
    if [int(index) for index, _ in layers] != list(range(29)):
        raise ValueError("missing or duplicate layer placement")
    for line in model_log.splitlines():
        if "cannot be used with preferred buffer type" in line and not re.fullmatch(
            r"done_getting_tensors: tensor 'token_embd\.weight' \([^)]*\) \(and 0 others\)"
            r" cannot be used with preferred buffer type CPU(?:_REPACK)?, using CPU instead",
            line,
        ):
            raise ValueError("unexpected tensor buffer fallback")
    devices = [device for _, device in layers]
    kv, = re.findall(r"^llama_kv_cache:\s+(\S+) KV buffer size", context_log, re.M)
    (key, value), = re.findall(r"^llama_kv_cache: size = .* K \((\w+)\): .* V \((\w+)\):",
                               context_log, re.M)
    flash = re.findall(r"^resolve_fused_ops: Flash Attention (enabled|disabled)\s*$", context_log, re.M)
    device_name = lambda device: "metal" if re.fullmatch(r"MTL\d+", device) else device
    return dict(transformer_devices=list(map(device_name, devices[:-1])),
                output_device=device_name(devices[-1]), kv_device=device_name(kv),
                kv_key=key, kv_value=value, flash_attention=flash == ["enabled"])


def completed_requests(raw, first_index=0):
    for index, block in enumerate(raw.split("context ")[1:], start=first_index):
        header, *rows = block.splitlines()
        context, n_batch, n_ubatch, threads, batch_threads = map(int, header.split())
        settings = dict(n_batch=n_batch, n_ubatch=n_ubatch, n_threads=threads,
                        n_threads_batch=batch_threads)
        batches, tokens = [], []
        for i, row in enumerate(rows):
            kind, *fields = row.split()
            values = list(map(int, fields))
            if kind == "token":
                token, position, seq, logits = values
                if logits not in (0, 1):
                    raise ValueError("invalid observed logits bit")
                tokens.append(dict(id=token, position=position, sequence=seq, logits=bool(logits)))
            elif kind == "batch":
                before, after = values
                batches.append(dict(depth_before=before, depth_after=after, tokens=tokens))
                tokens = []
            elif kind == "done" and i == len(rows) - 1 and not tokens:
                (request, elapsed, swap_before, swap_after, page_size, peak_rss, before_ns,
                 after_ns, pressure_before, pressure_after, thermal_before, thermal_after, pid,
                 physical, peak_physical) = values
                if request != index or min(elapsed, page_size, peak_rss, physical) <= 0 or peak_physical < physical or not 0 <= swap_before <= swap_after:
                    raise ValueError("invalid request telemetry")
                if not 0 < before_ns < after_ns or pid <= 0 or not all(
                    level in range(4) for level in (thermal_before, thermal_after)
                ):
                    raise ValueError("invalid environment telemetry")
                environment = dict(
                    request=request, before_ns=before_ns, after_ns=after_ns, process_id=pid,
                    pressure_before="normal" if pressure_before == 1 else "elevated",
                    pressure_after="normal" if pressure_after == 1 else "elevated",
                    thermal_before=("nominal", "fair", "serious", "critical")[thermal_before],
                    thermal_after=("nominal", "fair", "serious", "critical")[thermal_after],
                    interrupted=pressure_after != 1 or thermal_after > 1,
                )
                yield settings, dict(context=context, batches=batches, termination="fixed_count"), dict(
                    request=request, elapsed_ns=elapsed, swap_before_pages=swap_before,
                    swap_after_pages=swap_after, page_size=page_size, peak_rss_bytes=peak_rss,
                    phys_footprint_bytes=physical, peak_phys_footprint_bytes=peak_physical,
                ), environment
                break
            else:
                raise ValueError(f"invalid adapter output: {kind}")
        else:
            raise ValueError("incomplete request")
    if raw and not raw.startswith("context "):
        raise ValueError("unexpected adapter output prefix")


def projected(manifest, name):
    result = expected(manifest)
    result["control"] = control_settings(manifest)
    for section in (result, result["control"]):
        section["workloads"] = {name: section["workloads"][name]}
    return result


# Homebrew source provenance for the build recorded by the historical baseline.
KNOWN_BUILDS = {"7b923e60af99239b876f33c192b736623ab573cf": (13368, "7b923e60a")}


def sha256_stream(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def swap_sample():
    report = sp.check_output(["vm_stat"], text=True)
    page = re.search(r"page size of (\d+) bytes", report)
    count = re.search(r"^Swapouts:\s+(\d+)", report, re.M)
    if not page or not count:
        raise ValueError("cannot read host swap counters")
    return int(count[1]), int(page[1])


def compile_adapter(exe, revision):
    prefix = Path(sp.check_output(["brew", "--prefix", "llama.cpp"], text=True).strip()).resolve()
    source = read_json(prefix / "INSTALL_RECEIPT.json")["source"]
    build = KNOWN_BUILDS.get(source["scm_revision"])
    if not build or build[1] != revision:
        raise ValueError("Homebrew llama.cpp source revision mismatch")
    for package, version in (("llama", "1.2.0"), ("ggml", "1.4.0")):
        sp.run(["pkg-config", f"--exact-version={version}", package], check=True)
    flags = shlex.split(sp.check_output(["pkg-config", "--cflags", "--libs", "ggml"], text=True))
    command = ["clang", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
               "-I", prefix / "include", "-fobjc-arc", "-framework", "Foundation",
               MANIFEST.with_name("adapter.m"), *flags, prefix / "lib/libllama.dylib", "-o", exe]
    sp.run(command, check=True)
    exe.with_suffix(".build.json").write_text(canonical({
        "argv": list(map(str, command)),
        "source_revision": source["scm_revision"],
        "adapter_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
        "clang": sp.check_output(["clang", "--version"], text=True).strip(),
    }) + "\n", encoding="utf-8")
    if sp.check_output([exe, "version"], text=True).strip() != "1.2.0":
        raise ValueError("linked llama.cpp version mismatch")
    return build


def read_request(process, selector, captured):
    deadline = time.monotonic() + 600
    data = bytearray()
    while True:
        if not selector.select(max(0, deadline - time.monotonic())):
            raise ValueError("adapter request timed out")
        chunk = os.read(process.stdout.fileno(), 16384)
        if not chunk:
            raise ValueError("adapter exited without a completed request")
        captured.write(chunk.decode("ascii"))
        data.extend(chunk)
        if data.endswith(b"\n") and data.splitlines()[-1].startswith(b"done "):
            return data.decode("ascii")


def retain_completed(telemetry, environment_log, workload, metrics, environment):
    telemetry.update(metrics)
    print(canonical(dict(environment, workload=workload)), file=environment_log)
    if metrics["swap_after_pages"] > metrics["swap_before_pages"]:
        print(f"{workload} request {metrics['request']}: swap-outs increased", file=sys.stderr)


def finish_outer_swap(bracket, workload, request):
    if not bracket or "outer_swap_after_pages" in bracket or "outer_swap_error" in bracket:
        return
    try:
        after, page_size = swap_sample()
        before = bracket["outer_swap_before_pages"]
        if page_size != bracket["outer_swap_page_size"] or after < before:
            raise ValueError("inconsistent outer swap counters")
        bracket["outer_swap_after_pages"] = after
        if after > before:
            print(f"{workload} request {request}: outer swap-outs increased", file=sys.stderr)
    except (OSError, ValueError, sp.SubprocessError) as error:
        bracket["outer_swap_error"] = str(error)


def require_outer_swap(bracket, observed):
    if "outer_swap_error" in bracket:
        raise ValueError(f"outer swap sampling failed: {bracket['outer_swap_error']}")
    if "outer_swap_after_pages" not in bracket:
        raise ValueError("missing outer swap bracket")
    if (bracket["outer_swap_page_size"] != observed["page_size"] or
            bracket["outer_swap_before_pages"] > observed["swap_before_pages"] or
            bracket["outer_swap_after_pages"] < observed["swap_after_pages"]):
        raise ValueError("outer swap bracket does not encompass native counters")


def capture(args):
    manifest = read_json(MANIFEST)
    spec = manifest["workloads"][args.workload]
    settings = manifest["llama_cpp"]
    want = projected(manifest, args.workload)
    tokens = [str(token["id"]) for batch in want["workloads"][args.workload]["batches"]
              for token in batch["tokens"]]
    args.directory.mkdir(mode=0o700)
    current = 0
    observed = {}
    outer_swap = {}
    with (args.directory / "requests.jsonl").open("x", buffering=1) as telemetry, (
        args.directory / "environment.jsonl"
    ).open("x", buffering=1) as environment_log:
        try:
            with tempfile.TemporaryDirectory() as temporary, args.model.open("rb") as model:
                exe = Path(temporary) / "adapter"
                build, revision = compile_adapter(exe, settings["revision"])
                size = os.fstat(model.fileno()).st_size
                sha256 = sha256_stream(model)
                model.seek(0)
                if (size, sha256) != (manifest["model"]["bytes"], manifest["model"]["sha256"]):
                    raise ValueError("GGUF does not match the pinned replay manifest")
                build_info = read_json(exe.with_suffix(".build.json"))
                (args.directory / "provenance.json").write_text(canonical(dict(
                    build_info, build=build, revision=revision, model_bytes=size, model_sha256=sha256
                )) + "\n", encoding="utf-8")
                with (args.directory / "adapter.log").open("x") as diagnostic, (
                    args.directory / "adapter.stdout"
                ).open("x", buffering=1) as captured, selectors.DefaultSelector() as selector:
                    read_gate, write_gate = os.pipe()
                    with os.fdopen(read_gate, "rb") as child_gate, os.fdopen(write_gate, "wb", buffering=0) as gate:
                        before, page_size = swap_sample()
                        outer_swap = dict(outer_swap_before_pages=before, outer_swap_page_size=page_size)
                        with sp.Popen([exe, *map(str, (args.requests, spec["context"], settings["threads"],
                                      settings["batch"], settings["microbatch"], spec["batch_width"],
                                      child_gate.fileno())), *tokens], stdin=model, stdout=sp.PIPE, bufsize=0,
                                      stderr=diagnostic, pass_fds=(child_gate.fileno(),)) as process:
                            selector.register(process.stdout, selectors.EVENT_READ)
                            try:
                                for current in range(args.requests):
                                    observed = {}
                                    if current:
                                        outer_swap = {}
                                        before, page_size = swap_sample()
                                        outer_swap = dict(outer_swap_before_pages=before, outer_swap_page_size=page_size)
                                    gate.write(b"g")
                                    raw = read_request(process, selector, captured)
                                    [(control, work, metrics, environment)] = completed_requests(raw, current)
                                    retain_completed(observed, environment_log, args.workload,
                                                     metrics, environment)
                                    finish_outer_swap(outer_swap, args.workload, current)
                                    require_outer_swap(outer_swap, observed)
                                    logs = re.split(r"^E01 REQUEST (\d+)\s*$",
                                                    (args.directory / "adapter.log").read_text(), flags=re.M)
                                    if logs[2 * current + 1] != str(current):
                                        raise ValueError("unexpected diagnostic request index")
                                    effective = placement(logs[0], logs[2 * current + 2])
                                    receipt = dict(version=manifest["version"], model={
                                        **manifest["model"], "bytes": size, "sha256": sha256,
                                    }, effective=effective, workloads={args.workload: work}, control={
                                        "engine": "llama.cpp", "revision": revision, "build": build,
                                        "workloads": {args.workload: control},
                                    })
                                    require_match(want, receipt, f"request {current}")
                                    if environment["interrupted"]:
                                        raise ValueError("pressure or thermal stop")
                                    (args.directory / f"receipt-{current}.json").write_text(canonical(receipt) + "\n")
                                    print(canonical(dict(observed, **outer_swap, workload=args.workload, status="ok")),
                                          file=telemetry)
                                if process.wait(timeout=10):
                                    current += 1
                                    observed = {}
                                    outer_swap = {}
                                    raise ValueError(f"adapter exited {process.returncode} after replay")
                            finally:
                                if process.poll() is None:
                                    process.kill()
        except (ValueError, OSError, IndexError, KeyError, sp.SubprocessError) as error:
            finish_outer_swap(outer_swap, args.workload, current)
            print(canonical(dict(observed, **outer_swap, workload=args.workload, request=current,
                                 status="failed", error=str(error))), file=telemetry)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--workload", required=True, choices=("pp512", "tg128"))
    parser.add_argument("--requests", type=int, choices=range(1, 7), default=1)
    args = parser.parse_args()
    try:
        capture(args)
    except (RuntimeError, ValueError, OSError, IndexError, KeyError, sp.SubprocessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
