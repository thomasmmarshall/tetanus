"""Study 002 checkpoint and token preflight. This module never starts a backend."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import os
from pathlib import Path
import re
import stat
import sys
from typing import BinaryIO, Iterator, Protocol

from harness.matched import Checkpoint, Request


MANIFEST = Path(__file__).resolve().parents[1] / "candidates.lock"
CLOSURE_POLICY = "qwen3-2507:end-think-only"
QUANTIZATION = "Q4_K_M"
START, END, THINK, END_THINK = 151644, 151645, 151667, 151668
BOUNDARIES = {
    "<|im_start|>": START, "<|im_end|>": END, "<think>": THINK, "</think>": END_THINK,
}
TEMPLATES = {
    Checkpoint.INSTRUCT_2507: (
        "qwen3-4b", "Qwen3-4B-Instruct-2507",
        "a06e946bb6b655725eafa393f4a9745d460374c9",
        "c979e0e71a3e21b8f208e6ab120d5cb29327885f29d2a8b18fda67a723798e18",
    ),
    Checkpoint.THINKING_2507: (
        "qwen3-4b-thinking-2507", "Qwen3-4B-Thinking-2507",
        "f40adb104d4d44aee52f398b60597c5866a973a3",
        "b988b9412541bc21aae0ee65ec1b8d5999940d6deb295265e7ac6cbff38f63bd",
    ),
}
RESERVED_SYNTAX = (
    "\0", "<|", "<think>", "</think>", "<tool_call>", "</tool_call>",
    "<tool_response>", "</tool_response>",
)
VOCAB_SIZE = 151936
ADDED_TOKENS = range(151643, 151669)


@dataclass(frozen=True)
class _Pin:
    filename: str
    size: int
    sha256: str
    template_sha256: str

    @property
    def artifact_id(self) -> str:
        return f"sha256:{self.sha256};template-sha256:{self.template_sha256}"


def _pin(checkpoint: Checkpoint) -> _Pin:
    if checkpoint not in TEMPLATES:
        raise ValueError("checkpoint is outside the fixed-mode Study 002 comparison")
    key, model_name, revision, template_sha = TEMPLATES[checkpoint]
    rows = [line.split() for line in MANIFEST.read_text(encoding="ascii").splitlines()]
    entries = [fields for fields in rows if fields and fields[0] == key]
    if len(entries) != 1 or len(entries[0]) != 6:
        raise ValueError("missing, duplicate or malformed checkpoint pin")
    _, repo, actual_revision, filename, size, sha = entries[0]
    if (repo, actual_revision, filename) != (
        f"unsloth/{model_name}-GGUF", revision, f"{model_name}-{QUANTIZATION}.gguf",
    ) or not re.fullmatch(r"[1-9][0-9]*", size) or not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise ValueError("checkpoint manifest does not match the template source and quantization")
    return _Pin(f"{key}.gguf", int(size), sha, template_sha)


def artifact_identity(checkpoint: Checkpoint) -> str:
    """Read the reviewed artifact identity without opening a model."""
    return _pin(checkpoint).artifact_id


@dataclass(frozen=True)
class VerifiedCheckpoint:
    checkpoint: Checkpoint
    model_file: BinaryIO
    artifact_id: str
    template_sha256: str


@contextmanager
def verify_checkpoint(
    checkpoint: Checkpoint, models_root: Path, *, uncached: bool = False,
) -> Iterator[VerifiedCheckpoint]:
    """Verify the open stream, optionally disabling Darwin caching during hashing."""
    if uncached and sys.platform != "darwin":
        raise RuntimeError("uncached checkpoint verification requires Darwin")
    pin = _pin(checkpoint)
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(Path(models_root) / pin.filename, flags), "rb") as model:
        fd = model.fileno()
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size != pin.size:
            raise ValueError("checkpoint must be a regular file of the locked byte length")
        digest = hashlib.sha256()
        # XNU defines F_NOCACHE as 48. Python may omit the constant.
        command = getattr(fcntl, "F_NOCACHE", 48)
        if uncached and fcntl.fcntl(fd, command, 1) != 0:
            raise OSError("could not disable checkpoint read caching")
        try:
            for block in iter(lambda: model.read(1024 * 1024), b""):
                digest.update(block)
        finally:
            if uncached and fcntl.fcntl(fd, command, 0) != 0:
                raise OSError("could not restore checkpoint read caching")
        after = os.fstat(fd)
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_size, after.st_mtime_ns, after.st_ctime_ns
        ) or digest.hexdigest() != pin.sha256:
            raise ValueError("checkpoint changed or its SHA-256 does not match the manifest")
        model.seek(0)
        yield VerifiedCheckpoint(checkpoint, model, pin.artifact_id, pin.template_sha256)


class Runtime(Protocol):
    template_bytes: bytes
    context_size: int

    def tokenize(
        self, text: str, *, add_special: bool, parse_special: bool,
    ) -> tuple[int, ...]: ...

    def detokenize(self, tokens: tuple[int, ...]) -> str: ...

    def is_eog(self, token: int) -> bool: ...


@dataclass(frozen=True)
class PreparedRequest:
    prompt_tokens: tuple[int, ...]
    thought_end: int | None
    forced_closure: tuple[int, ...]
    answer_end: int
    label_tokens: dict[str, tuple[int, ...]]
    required_context: int


def _tokens(runtime: Runtime, text: str, *, parse_special: bool) -> tuple[int, ...]:
    ids = tuple(runtime.tokenize(text, add_special=False, parse_special=parse_special))
    if not ids or any(type(token) is not int or not 0 <= token < VOCAB_SIZE for token in ids):
        raise ValueError("invalid tokenizer IDs")
    if runtime.detokenize(ids) != text:
        raise ValueError("tokenizer round-trip changed the input bytes")
    return ids


def prepare_request(
    verified: VerifiedCheckpoint, request: Request, runtime: Runtime,
) -> PreparedRequest:
    """Prepare the single-user fixed-mode branch and exact final token choices."""
    arm = request.arm
    if (verified.model_file.closed or arm.checkpoint is not verified.checkpoint
            or arm.artifact_id != verified.artifact_id or arm.quantization != QUANTIZATION
            or arm.enable_thinking is not None):
        raise ValueError("arm does not match the verified fixed-mode checkpoint")
    thinking = arm.checkpoint is Checkpoint.THINKING_2507
    if (type(arm.reasoning_limit) is not int
            or (thinking and (arm.reasoning_limit <= 0 or arm.closure_policy != CLOSURE_POLICY))
            or (not thinking and (arm.reasoning_limit != 0 or arm.closure_policy is not None))):
        raise ValueError("arm has an invalid reasoning budget or closure policy")
    if (type(request.final_limit) is not int or request.final_limit <= 0
            or type(request.context_limit) is not int or request.context_limit <= 0
            or type(runtime.context_size) is not int or request.context_limit > runtime.context_size):
        raise ValueError("requested token budgets exceed the supported context")
    if hashlib.sha256(runtime.template_bytes).hexdigest() != verified.template_sha256:
        raise ValueError("embedded chat template differs from the pinned converter template")

    prompt = request.prompt
    if not prompt.strip() or any(marker in prompt for marker in RESERVED_SYNTAX):
        raise ValueError("user prompt is empty or contains template syntax")
    for marker, token in BOUNDARIES.items():
        if _tokens(runtime, marker, parse_special=True) != (token,):
            raise ValueError("unexpected template boundary token")
    if not runtime.is_eog(END) or any(runtime.is_eog(token) for token in (START, THINK, END_THINK)):
        raise ValueError("unexpected generation termination semantics")

    # Exact single-user generation branch of both pinned Jinja templates.
    rendered = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    expected_controls = (START, END, START)
    if thinking:
        rendered += "<think>\n"
        expected_controls += (THINK,)
    prompt_ids = _tokens(runtime, rendered, parse_special=True)
    if (prompt_ids[0] != START
            or tuple(token for token in prompt_ids if token in ADDED_TOKENS) != expected_controls
            or any(runtime.is_eog(token) for token in prompt_ids if token != END)):
        raise ValueError("rendered prompt contains unexpected control tokens")

    labels = {}
    if len(request.choices) < 2:
        raise ValueError("need at least two final choices")
    for label in request.choices:
        if (not label or label != label.strip() or label in labels
                or any(marker in label for marker in RESERVED_SYNTAX)):
            raise ValueError("invalid or duplicate final label")
        ids = _tokens(runtime, label, parse_special=False)
        if (len(ids) + 1 > request.final_limit
                or any(token in ADDED_TOKENS or runtime.is_eog(token) for token in ids)
                or runtime.detokenize((*ids, END)) != label + "<|im_end|>"):
            raise ValueError("final label or its terminator cannot fit the exact token grammar")
        labels[label] = ids
    if len(set(labels.values())) != len(labels):
        raise ValueError("ambiguous final choice token paths")

    closure = (END_THINK,) if thinking else ()
    required = len(prompt_ids) + arm.reasoning_limit + len(closure) + request.final_limit
    if required > request.context_limit:
        raise ValueError("prompt and reserved generation exceed requested context")
    return PreparedRequest(prompt_ids, END_THINK if thinking else None, closure, END,
                           labels, required)
