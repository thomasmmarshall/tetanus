"""Single-checkpoint native workers. No model or KV state crosses a sweep."""
from contextlib import contextmanager
import multiprocessing
import resource
import pickle
import socket
import time

from live.adapter import LiveAdapter, validate_prepared
from live.native import LLAMA_BUILD, GGML_VERSION, LLAMA_VERSION, RuntimeSettings, open_model
from plan import canonical, digest
from preflight.check import prepare_request, verify_checkpoint


def validate_runtime(runtime, settings, *, diagnostic_microbatch=None):
    controls = dict(backend=LLAMA_BUILD.decode("ascii"), llama_version=LLAMA_VERSION,
                    ggml_version=GGML_VERSION, device="MTL0", requested_gpu_layers=-1,
                    kv_type="f16", flash_attention="disabled", context_limit=settings["context_limit"],
                    allocated_context_capacity=settings["context_limit"], batch=settings["batch_size"],
                    microbatch=(settings["batch_size"] if diagnostic_microbatch is None
                                else diagnostic_microbatch), threads=settings["threads"],
                    batch_threads=settings["threads"], sequences=1,
                    sampling="greedy-lowest-token-id-on-tie")
    if canonical(runtime) != canonical(controls):
        raise ValueError("runtime controls differ from registration")


def fingerprint(prepared):
    control = dict(ids=prepared.prompt_tokens, labels=dict(prepared.label_tokens),
                   thought_end=prepared.thought_end, closure=prepared.forced_closure,
                   end=prepared.answer_end, required=prepared.required_context)
    return dict(sha256=digest(canonical(control).encode()), prompt_tokens=len(prepared.prompt_tokens),
                required=prepared.required_context, end=prepared.answer_end,
                final_lengths={k: len(v) + 1 for k, v in prepared.label_tokens.items()},
                thought_end=prepared.thought_end, closure=list(prepared.forced_closure))


def worker(pipe, model_dir, library, checkpoint, runtime, preflight):
    # Spawn starts a blank interpreter. Only public requests enter this process.
    try:
        with verify_checkpoint(checkpoint, model_dir) as verified, open_model(
                library, verified, runtime) as session:
            if preflight:
                session.validate_context_capacity()
                validate_runtime(session.effective_settings, dict(
                    context_limit=runtime.context_limit, batch_size=runtime.batch, threads=runtime.threads))
            pipe.send(("ready", verified.artifact_id))
            while True:
                message = pipe.recv()
                if message is None:
                    break
                request, expected = message
                prepared = prepare_request(verified, request, session)
                proof = fingerprint(prepared)
                if preflight:
                    validate_prepared(request, prepared, session)
                    receipt = None
                else:
                    if proof != expected:
                        raise ValueError("token plan changed after preflight")
                    receipt = LiveAdapter(session, lambda *_: prepared)(request)
                pipe.send(("cell", proof, receipt, session.effective_settings))
        pipe.send(("closed", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    finally:
        pipe.close()


class Channel:
    """Trusted socket pair with one absolute deadline across each entire frame."""
    LIMIT = 1 << 20

    def __init__(self, sock):
        self.sock = sock

    def _timeout(self, deadline):
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0:
            raise TimeoutError("worker transport")
        self.sock.settimeout(remaining)

    def send(self, value, deadline=None):
        data = pickle.dumps(value)
        if len(data) > self.LIMIT:
            raise ValueError("oversized worker frame")
        self._timeout(deadline)
        self.sock.sendall(len(data).to_bytes(4, "big") + data)

    def _read(self, size, deadline):
        data = bytearray()
        while len(data) < size:
            self._timeout(deadline)
            try:
                chunk = self.sock.recv(size - len(data))
            except socket.timeout as exc:
                raise TimeoutError("worker transport") from exc
            if not chunk:
                raise EOFError("incomplete worker frame")
            data.extend(chunk)
        return data

    def recv(self, deadline=None):
        size = int.from_bytes(self._read(4, deadline), "big")
        if not 0 < size <= self.LIMIT:
            raise ValueError("invalid worker frame")
        return pickle.loads(self._read(size, deadline))

    def close(self):
        self.sock.close()


class Session:
    def __init__(self, pipe, process):
        self.pipe = pipe
        self.process = process

    def receive(self, tag, deadline):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(tag)
        message = self.pipe.recv(deadline)
        if time.monotonic() >= deadline:
            raise TimeoutError(tag)
        if message[0] != tag:
            raise ValueError("out of sequence worker response")
        return message[1:]

    def cell(self, request, expected, deadline):
        try:
            self.pipe.send((request, expected), deadline)
            return self.receive("cell", deadline)
        except BaseException:
            if self.process.is_alive():
                self.process.kill()
            self.process.join()
            raise


@contextmanager
def start(model_dir, library, arm, controls, preflight, deadline, emit):
    runtime = RuntimeSettings(controls["context_limit"], controls["batch_size"],
                              controls["threads"], controls["metal"])
    context = multiprocessing.get_context("spawn")
    parent, child = map(Channel, socket.socketpair())
    process = context.Process(target=worker, args=(child, model_dir, library, arm.checkpoint,
                                                   runtime, preflight))
    begin = time.monotonic_ns()
    process.start()
    child.close()
    session = Session(parent, process)
    try:
        if session.receive("ready", deadline) != (arm.artifact_id,):
            raise ValueError("wrong loaded checkpoint")
        emit(dict(event="loaded", artifact=arm.artifact_id, elapsed_ns=time.monotonic_ns() - begin))
        yield session
        parent.send(None, deadline)
        peak, = session.receive("closed", deadline)
        process.join(max(0, deadline - time.monotonic()))
        if process.exitcode != 0:
            raise RuntimeError("worker exit failure")
        emit(dict(event="closed", peak_rss_bytes=peak))
    finally:
        parent.close()
        if process.is_alive():
            process.kill()
        process.join()
        process.close()
