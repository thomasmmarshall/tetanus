"""Run from the repository root on macOS with the debug CLI built."""
import contextlib
import hashlib
import http.client
import json
import os
from pathlib import Path
import random
import re
import secrets
import signal
import socket
import subprocess as sp
import sys
import time
from typing import Protocol

CLI = ["target/debug/tetanus", "evaluate"]
MAX_CALLS = 24
MAX_TOKENS = 256
TEMPERATURE = 0
SEED = 42
SLOTS = 1
CONTEXT = 4096
THINKING = False
CACHE_RAM = 0
FACTS = [
    ("Capital of Japan?", "Tokyo"), ("Chemical symbol for gold?", "Au"),
    ("Largest planet in the Solar System?", "Jupiter"),
    ("Which country contains the city of Lima?", "Peru"),
    ("Who wrote Hamlet? Surname only.", "Shakespeare"),
    ("How many sides has a hexagon? Use a digit.", "6"),
    ("Capital of Kenya?", "Nairobi"), ("Chemical symbol for sodium?", "Na"),
]
FORMAT = ("\nTo use a command, reply only with CALL followed by a space and one "
          "command, for example CALL ls. Wait for its result. Otherwise return "
          "only the five answer lines. No Markdown.")


class Backend(Protocol):
    def generate(self, messages: list, remaining: int) -> tuple[str, int, str]:
        """Return assistant text, charged generated tokens and stop reason."""
        ...


class ContextLimit(Exception):
    pass


class Llama:
    def __init__(self, port, key, grammar=None):
        self.port, self.key, self.grammar = port, key, grammar

    def generate(self, messages, remaining):
        payload = dict(messages=messages, temperature=TEMPERATURE, seed=SEED, max_tokens=remaining,
                       model="local")
        if self.grammar is not None:
            payload["grammar"] = self.grammar
        with contextlib.closing(http.client.HTTPConnection("127.0.0.1", self.port, timeout=65)) as conn:
            conn.request("POST", "/v1/chat/completions", json.dumps(payload), {"Content-Type": "application/json",
                                 "Authorization": "Bearer " + self.key})
            response = conn.getresponse()
            data = json.load(response)
            if response.status != 200:
                if data.get("error", {}).get("type") == "exceed_context_size_error":
                    raise ContextLimit
                raise RuntimeError(data)
            choice = data["choices"][0]
            return (choice["message"].get("content") or "", data["usage"]["completion_tokens"],
                    choice["finish_reason"])


def swaps():
    return int(re.search(r"Swapouts:\s+(\d+)", sp.check_output(["vm_stat"], text=True))[1])


def server_env(key):
    clean = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_")}
    return {**clean, "LLAMA_API_KEY": key}


@contextlib.contextmanager
def server(name, *, verified=None):
    rows = Path("experiments/baseline-models.lock").read_text().splitlines()
    entry = next(tuple(line.split()) for line in rows if line.split()[0] == name)
    _, _, _, _, size, digest = entry
    path = Path(os.getenv("TETANUS_MODELS_DIR", "models")) / (name + ".gguf")
    if int(size) >= 8_000_000_000 or path.stat().st_size != int(size):
        raise ValueError("unexpected or oversized model")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    if h.hexdigest() != digest:
        raise ValueError("manifest mismatch")
    if verified is not None:
        verified(entry)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_hex(32)
    with sp.Popen(["llama-server", "--offline", "--no-ui", "--host", "127.0.0.1",
                   "--port", str(port), "-m", str(path), "-np", str(SLOTS), "-c", str(CONTEXT),
                   "--reasoning", "on" if THINKING else "off", "--cache-ram", str(CACHE_RAM)],
                  env=server_env(key)) as proc:
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError("server exited")
                try:
                    with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=2)) as conn:
                        conn.request("GET", "/health")
                        if conn.getresponse().status == 200:
                            break
                except OSError:
                    pass
                time.sleep(.25)
            else:
                raise RuntimeError("startup failed")
            yield Llama(port, key)
        finally:
            proc.terminate()


def evaluate(*args, answer=""):
    return sp.check_output(CLI + list(args), input=answer, text=True).strip()


def command(proc, cmd):
    oversized = len(cmd.encode()) > 4096 + len("scratch-set ")
    # An empty command is rejected by Rust and still debits its budget meter.
    proc.stdin.write(b"\n" if oversized else (cmd + "\n").encode())
    proc.stdin.flush()
    status, size = proc.stdout.readline().split()
    result = proc.stdout.read(int(size))
    if len(result) != int(size):
        raise RuntimeError("short tool reply")
    if oversized and result == b"unsupported virtual command":
        return "error command exceeds the byte limit"
    return status.decode() + " " + result.decode()


def score_purchase(row, reply, evaluator):
    score = evaluator("score", str(row["id"]), row["world"], answer=reply)
    if "schema_error" in score:
        trimmed = re.sub(r"[ \t]+(?=\r?$)", "", reply, flags=re.MULTILINE)
        if trimmed != reply:
            check = evaluator("score", str(row["id"]), row["world"], answer=trimmed)
            row["trim_valid"] = "schema_error" not in check
            row["trim_correct"] = check.startswith("correct=true")
    row["correct"] = score.startswith("correct=true")
    row["failure"] = "schema" if "schema_error" in score else ",".join(
        re.findall(r"(decision|amounts|evidence|missing)=false", score))


def episode(engine: Backend, row, prompt, tool=None, *, grade=None, observe=None):
    messages = [dict(role="user", content=prompt)]
    seen = set()
    while row["tokens"] < MAX_TOKENS:
        reply, tokens, stop = engine.generate(messages, MAX_TOKENS - row["tokens"])
        row["tokens"] += tokens
        if stop == "tool_calls":
            row["failure"] = "protocol"
            return
        if stop not in ("stop", "length"):
            raise RuntimeError(f"unexpected finish reason {stop}")
        if stop == "length" or row["tokens"] > MAX_TOKENS:
            row["failure"] = "length"
            return
        call = re.fullmatch(r"CALL ([^\r\n]+)", reply.strip()) if tool else None
        if not call:
            if grade is not None:
                grade(row, reply)
            elif row["arm"] == "recall":
                row["correct"] = reply.strip().casefold() == FACTS[row["id"]][1].casefold()
                row["failure"] = "" if row["correct"] else "recall"
            else:
                score_purchase(row, reply, evaluate)
            return
        if row["calls"] >= MAX_CALLS:
            row["failure"] = "calls"
            return
        cmd = call[1]
        row["calls"] += 1
        row["repeats"] += int(cmd in seen)
        seen.add(cmd)
        result = command(tool, cmd)
        row["invoice"] |= cmd.startswith("cat ") and result.startswith("ok Invoice ")
        row["errors"] += int(result.startswith("error "))
        if observe is not None:
            observe(row, cmd, result)
        messages.extend([dict(role="assistant", content=reply), dict(role="user", content=result)])
    row["failure"] = "length"


def timeout(*_):
    raise TimeoutError


def new_row(arm, i, world):
    return dict(arm=arm, id=i, world=world, correct=False, calls=0, repeats=0,
                errors=0, invoice=False, tokens=0, trim_valid=False, trim_correct=False)


def timed_episode(engine, row, prompt, session, **hooks):
    with session as tool:
        start_pages = swaps()
        start = time.monotonic()
        signal.alarm(60)
        try:
            episode(engine, row, prompt, tool, **hooks)
        except ContextLimit:
            row.update(correct=False, failure="context")
        except TimeoutError:
            row.update(correct=False, failure="timeout", tokens=None)
        finally:
            signal.alarm(0)
        row["ms"] = round(1000 * (time.monotonic() - start))
        row["swap_pages"] = swaps() - start_pages
    return row


def run(engine, arm, i, world):
    row = new_row(arm, i, world)
    if arm == "recall":
        prompt = FACTS[i][0] + " Reply with just the answer, no punctuation."
        session = contextlib.nullcontext()
    else:
        prompt = evaluate("case", str(i), world, *arm.split("-")) + FORMAT
        session = sp.Popen(CLI + ["tools", str(i), world], stdin=sp.PIPE, stdout=sp.PIPE)
    return timed_episode(engine, row, prompt, session)


def cases():
    jobs = [(a + "-" + b, i, w) for a in ("inline", "tools")
            for b in ("minimal", "checklist") for i in range(1, 21) for w in "ab"]
    jobs.extend(("recall", i, "") for i in range(len(FACTS)))
    random.Random(42).shuffle(jobs)
    return jobs


if __name__ == "__main__":
    signal.signal(signal.SIGALRM, timeout)
    for model in sys.argv[1:]:
        before = swaps()
        with server(model) as backend:
            for job in cases():
                print(json.dumps(dict(model=model, **run(backend, *job))), flush=True)
        print(model, "whole run swap-out delta", swaps() - before, file=sys.stderr)
