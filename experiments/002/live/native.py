"""Binding to the pinned native llama.cpp library for Study 002."""
from contextlib import contextmanager
import ctypes as c
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import shlex
import subprocess
from threading import Lock
from typing import Optional


HERE = Path(__file__).resolve().parent
LLAMA_VERSION = "1.2.0"
GGML_VERSION = "1.4.0"
LLAMA_BUILD = b"1.2.0 (build 13368, commit 7b923e60a)"
SIZE_LIMIT = 2**31 - 1
VOCAB = 151936
_BACKEND = Lock()

_HANDLE = c.c_void_p
_ID = c.c_int32
_IDS = c.POINTER(_ID)
_BOOL = c.c_bool


@dataclass(frozen=True)
class RuntimeSettings:
    context_limit: int = 2048
    batch: int = 512
    threads: int = 4
    metal: bool = True
    microbatch: Optional[int] = None

    def __post_init__(self):
        if self.microbatch is None:
            object.__setattr__(self, "microbatch", self.batch)
        if (type(self.metal) is not bool
                or any(type(value) is not int or not 0 < value <= SIZE_LIMIT
                       for value in (self.context_limit, self.batch, self.threads, self.microbatch))
                or self.microbatch > self.batch
                or self.batch > self.context_limit):
            raise ValueError("invalid native runtime settings")


def compile_shim(output: Path) -> Path:
    """Compile in the launcher's private directory, with the registered toolchain."""
    output = Path(output).absolute()
    version = subprocess.run(["llama-server", "--version"], check=True,
                             capture_output=True, timeout=10)
    if b"version: " + LLAMA_BUILD not in (version.stdout + version.stderr).splitlines():
        raise RuntimeError("unexpected llama.cpp build")
    for package, version in (("llama", LLAMA_VERSION), ("ggml", GGML_VERSION)):
        subprocess.run(["pkg-config", "--exact-version=" + version, package],
                       check=True, timeout=10)
    flags = shlex.split(subprocess.check_output(
        ["pkg-config", "--cflags", "--libs", "llama", "ggml"], text=True, timeout=10))
    subprocess.run([
        "clang", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-dynamiclib",
        str(HERE / "shim.c"), *flags, "-o", str(output),
    ], check=True, timeout=30)
    return output


def _bind(path):
    lib = c.CDLL(str(Path(path).resolve(strict=True)))
    signatures = {
        "version": (c.c_char_p,),
        "backend_init": (None,),
        "backend_free": (None,),
        "model_open": (_HANDLE, c.c_int, _BOOL),
        "model_free": (None, _HANDLE),
        "vocabulary_open": (_HANDLE, c.c_int),
        "vocabulary_context_train": (_ID, _HANDLE),
        "vocabulary_free": (None, _HANDLE),
        "template": (c.c_char_p, _HANDLE),
        "context_train": (_ID, _HANDLE),
        "is_eog": (_ID, _HANDLE, _ID),
        "tokenize": (_ID, _HANDLE, c.c_char_p, _ID, _IDS, _ID, _BOOL, _BOOL),
        "detokenize": (_ID, _HANDLE, _IDS, _ID, c.POINTER(c.c_char), _ID),
        "context_open_batched": (_HANDLE, _HANDLE, _ID, _ID, _ID, _ID, _BOOL),
        "context_free": (None, _HANDLE),
        "context_capacity": (c.c_uint32, _HANDLE),
        "append": (_BOOL, _HANDLE, _IDS, _ID),
        "greedy": (_ID, _HANDLE, _IDS, _ID),
    }
    for name, (result, *arguments) in signatures.items():
        function = getattr(lib, "study_" + name)
        function.restype = result
        function.argtypes = arguments
    if lib.study_version() != LLAMA_VERSION.encode("ascii"):
        raise RuntimeError("unexpected linked llama.cpp release")
    return lib


def _id(token):
    if type(token) is not int or not 0 <= token < VOCAB:
        raise ValueError("token ID out of range")
    return token


def _ids(tokens):
    return (_ID * len(tokens))(*map(_id, tokens))


class _Context:
    def __init__(self, lib, handle):
        self.lib = lib
        self.handle = handle

    def _live(self):
        if not self.handle:
            raise RuntimeError("native context closed")
        return self.handle

    def append(self, tokens):
        if not self.lib.study_append(self._live(), _ids(tokens), len(tokens)):
            raise RuntimeError("llama.cpp decode failed")

    def greedy(self, allowed=None):
        if allowed is not None and not allowed:
            raise ValueError("empty final token mask")
        token = self.lib.study_greedy(self._live(), None if allowed is None else _ids(allowed),
                                      0 if allowed is None else len(allowed))
        if token < 0:
            raise RuntimeError("could not choose a finite next token")
        return _id(token)


class _Vocabulary:
    def __init__(self, lib, model, verified, settings, training_context):
        self.lib = lib
        self.model = model
        self.verified = verified
        self.settings = settings
        self.template_bytes = lib.study_template(model)
        self.context_size = min(settings.context_limit, training_context)
        if (not self.template_bytes
                or sha256(self.template_bytes).hexdigest() != verified.template_sha256):
            raise RuntimeError("loaded chat template does not match the verified checkpoint")
        if self.context_size != settings.context_limit:
            raise RuntimeError("registered context exceeds training context")

    def _live(self):
        if not self.model:
            raise RuntimeError("native model closed")
        return self.model

    def tokenize(self, text, *, add_special, parse_special):
        data = text.encode("utf-8")
        length = len(data)
        model = self._live()
        needed = -self.lib.study_tokenize(model, data, length, None, 0, add_special, parse_special)
        if not 0 <= needed <= SIZE_LIMIT:
            raise RuntimeError("invalid llama.cpp tokenizer length")
        result = (_ID * needed)()
        if self.lib.study_tokenize(model, data, length, result, needed,
                                   add_special, parse_special) != needed:
            raise RuntimeError("llama.cpp tokenization changed size")
        return tuple(map(_id, result))

    def detokenize(self, tokens):
        ids = _ids(tokens)
        model = self._live()
        needed = -self.lib.study_detokenize(model, ids, len(ids), None, 0)
        if not 0 <= needed <= SIZE_LIMIT:
            raise RuntimeError("invalid llama.cpp detokenizer length")
        result = c.create_string_buffer(needed)
        if self.lib.study_detokenize(model, ids, len(ids), result, needed) != needed:
            raise RuntimeError("llama.cpp detokenization changed size")
        return result.raw.decode("utf-8")

    def is_eog(self, token):
        return bool(self.lib.study_is_eog(self._live(), _id(token)))


class _Session(_Vocabulary):
    def __init__(self, lib, model, verified, settings):
        super().__init__(lib, model, verified, settings, lib.study_context_train(model))
        self.capacity = None
        self.context_live = False

    @contextmanager
    def open_context(self, context_limit, seed):
        settings = self.settings
        if (context_limit != settings.context_limit or type(seed) is not int
                or not 0 <= seed < 2**32):
            raise ValueError("request disagrees with native context or seed registration")
        if self.context_live:
            raise RuntimeError("only one native context per model session")
        # Greedy selection never draws from an RNG. Validate the case seed without
        # passing it to a random sampler.
        handle = self.lib.study_context_open_batched(
            self._live(), context_limit, settings.batch, settings.microbatch, settings.threads, settings.metal)
        if not handle:
            raise RuntimeError("llama.cpp could not establish the registered context")
        context = _Context(self.lib, handle)
        self.context_live = True
        try:
            actual = self.lib.study_context_capacity(handle)
            if actual != context_limit or (self.capacity is not None and actual != self.capacity):
                raise RuntimeError("native context capacity drift")
            self.capacity = actual
            yield context
        finally:
            context.handle = None
            self.context_live = False
            self.lib.study_context_free(handle)

    def validate_context_capacity(self):
        with self.open_context(self.settings.context_limit, seed=0):
            return self.capacity

    @property
    def effective_settings(self):
        return {
            "backend": LLAMA_BUILD.decode("ascii"),
            "llama_version": LLAMA_VERSION,
            "ggml_version": GGML_VERSION,
            "device": "MTL0" if self.settings.metal else "CPU",
            "requested_gpu_layers": -1 if self.settings.metal else 0,
            "kv_type": "f16",
            "flash_attention": "disabled",
            "context_limit": self.settings.context_limit,
            "allocated_context_capacity": self.capacity,
            "batch": self.settings.batch,
            "microbatch": self.settings.microbatch,
            "threads": self.settings.threads,
            "batch_threads": self.settings.threads,
            "sequences": 1,
            "sampling": "greedy-lowest-token-id-on-tie",
        }


@contextmanager
def open_model(library_path, verified, settings, *, after_backend=None):
    """Load exactly the verified open artifact, and release it once the block ends."""
    if not _BACKEND.acquire(blocking=False):
        raise RuntimeError("only one native model session per process")
    try:
        lib = _bind(library_path)
        lib.study_backend_init()
        try:
            if after_backend is not None:
                after_backend()
            stream = verified.model_file
            stream.seek(0)
            model = lib.study_model_open(stream.fileno(), settings.metal)
            if not model:
                raise RuntimeError("could not load verified 4B checkpoint")
            try:
                session = _Session(lib, model, verified, settings)
                try:
                    yield session
                finally:
                    session.model = None
            finally:
                lib.study_model_free(model)
        finally:
            lib.study_backend_free()
    finally:
        _BACKEND.release()


@contextmanager
def open_vocabulary(library_path, verified, settings):
    """Open the verified artifact's native vocabulary without backend initialization."""
    if not _BACKEND.acquire(blocking=False):
        raise RuntimeError("only one native model session per process")
    try:
        lib = _bind(library_path)
        stream = verified.model_file
        stream.seek(0)
        model = lib.study_vocabulary_open(stream.fileno())
        if not model:
            raise RuntimeError("could not load verified 4B checkpoint vocabulary")
        try:
            vocabulary = _Vocabulary(
                lib, model, verified, settings, lib.study_vocabulary_context_train(model))
            try:
                yield vocabulary
            finally:
                vocabulary.model = None
        finally:
            lib.study_vocabulary_free(model)
    finally:
        _BACKEND.release()
