"""Collect local E01 llama.cpp receipts on the reserved physical Mac."""

import argparse
import hashlib
import os
import re
import shlex
import subprocess as sp
import sys
import tempfile
from pathlib import Path

from check_replay import MANIFEST, canonical, control_settings, expected, read_json, require_match


def placement(model_log, context_log):
    layers = re.findall(r"^load_tensors: layer\s+(\d+) assigned to device (\S+),", model_log, re.M)
    if [int(index) for index, _ in layers] != list(range(29)):
        raise ValueError("missing or duplicate layer placement")
    devices = [device for _, device in layers]
    kv, = re.findall(r"^llama_kv_cache:\s+(\S+) KV buffer size", context_log, re.M)
    (key, value), = re.findall(r"^llama_kv_cache: size = .* K \((\w+)\): .* V \((\w+)\):",
                               context_log, re.M)
    flash = re.findall(r"^resolve_fused_ops: Flash Attention (enabled|disabled)\s*$", context_log, re.M)
    device_name = lambda device: "metal" if re.fullmatch(r"MTL\d+", device) else device
    return dict(transformer_devices=list(map(device_name, devices[:-1])),
                output_device=device_name(devices[-1]), kv_device=device_name(kv),
                kv_key=key, kv_value=value, flash_attention=flash == ["enabled"])


def completed_requests(raw):
    for index, block in enumerate(raw.split("context ")[1:]):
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
                 after_ns, pressure_before, pressure_after, thermal_before, thermal_after, pid) = values
                if request != index or min(elapsed, page_size, peak_rss) <= 0 or not 0 <= swap_before <= swap_after:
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


def compile_adapter(exe, revision):
    prefix = Path(sp.check_output(["brew", "--prefix", "llama.cpp"], text=True).strip()).resolve()
    source = read_json(prefix / "INSTALL_RECEIPT.json")["source"]
    if not source["scm_revision"].startswith(revision):
        raise ValueError("Homebrew llama.cpp source revision mismatch")
    for package, version in (("llama", "1.2.0"), ("ggml", "1.4.0")):
        sp.run(["pkg-config", f"--exact-version={version}", package], check=True)
    flags = shlex.split(sp.check_output(["pkg-config", "--cflags", "--libs", "ggml"], text=True))
    sp.run(["clang", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
            "-I", prefix / "include", "-fobjc-arc", "-framework", "Foundation", MANIFEST.with_name("adapter.m"), *flags,
            prefix / "lib/libllama.dylib", "-o", exe], check=True)
    if sp.check_output([exe, "version"], text=True).strip() != "1.2.0":
        raise ValueError("linked llama.cpp version mismatch")
    return source["scm_revision"][:len(revision)]


def capture(args):
    manifest = read_json(MANIFEST)
    spec = manifest["workloads"][args.workload]
    settings = manifest["llama_cpp"]
    want = projected(manifest, args.workload)
    tokens = [str(token["id"]) for batch in want["workloads"][args.workload]["batches"]
              for token in batch["tokens"]]
    args.directory.mkdir(mode=0o700)
    current = 0
    with (args.directory / "requests.jsonl").open("x", buffering=1) as telemetry, (
        args.directory / "environment.jsonl"
    ).open("x", buffering=1) as environment_log:
        try:
            with tempfile.TemporaryDirectory() as temporary, args.model.open("rb") as model:
                exe = Path(temporary) / "adapter"
                revision = compile_adapter(exe, settings["revision"])
                size = os.fstat(model.fileno()).st_size
                sha256 = hashlib.file_digest(model, "sha256").hexdigest()
                model.seek(0)
                if (size, sha256) != (manifest["model"]["bytes"], manifest["model"]["sha256"]):
                    raise ValueError("GGUF does not match the pinned replay manifest")
                with (args.directory / "adapter.log").open("x") as diagnostic, (
                    args.directory / "adapter.stdout"
                ).open("x") as captured:
                    result = sp.run([exe, *map(str, (args.requests, spec["context"], settings["threads"],
                                    settings["batch"], settings["microbatch"], spec["batch_width"])),
                                     *tokens], stdin=model, stdout=captured, stderr=diagnostic, timeout=600)
            logs = re.split(r"^E01 REQUEST (\d+)\s*$",
                            (args.directory / "adapter.log").read_text(), flags=re.M)
            raw = (args.directory / "adapter.stdout").read_text()
            for control, work, metrics, environment in completed_requests(raw):
                if current >= args.requests or logs[2 * current + 1] != str(current):
                    raise ValueError("unexpected diagnostic request index")
                effective = placement(logs[0], logs[2 * current + 2])
                receipt = dict(version=manifest["version"], model={
                    **manifest["model"], "bytes": size, "sha256": sha256,
                }, effective=effective, workloads={args.workload: work}, control={
                    "engine": "llama.cpp", "revision": revision, "build": settings["build"],
                    "workloads": {args.workload: control},
                })
                require_match(want, receipt, f"request {current}")
                (args.directory / f"receipt-{current}.json").write_text(canonical(receipt) + "\n")
                print(canonical(dict(environment, workload=args.workload)), file=environment_log)
                status = dict(metrics, workload=args.workload,
                              status="failed" if environment["interrupted"] else "ok")
                print(canonical(status), file=telemetry)
                if metrics["swap_after_pages"] > metrics["swap_before_pages"]:
                    print(f"{args.workload} request {current}: swap-outs increased", file=sys.stderr)
                current += 1
                if environment["interrupted"]:
                    raise RuntimeError(f"{args.workload}: pressure or thermal stop")
            if result.returncode or current != args.requests:
                raise ValueError(f"adapter exited {result.returncode} after {current} validated requests")
        except (ValueError, OSError, IndexError, KeyError, sp.SubprocessError) as error:
            print(canonical(dict(workload=args.workload, request=current, status="failed", error=str(error))),
                  file=telemetry)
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
