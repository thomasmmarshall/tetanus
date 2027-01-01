"""Independent CPU Qwen3 trace on the manifest-pinned GGUF, using GGML and PyTorch."""

import argparse
import ctypes as C
from dataclasses import dataclass
import hashlib
import heapq
import json
import math
import os
from pathlib import Path


MANIFEST = Path(__file__).resolve().parents[1] / "baseline-models.lock"
MODEL_ID = "qwen3-1.7b"
MATRIX_TILE_ROWS = 512
MAX_TOKENS = 16
GGUF_U32, GGUF_F32, GGUF_STRING, GGUF_ARRAY = 4, 6, 8, 9
F32, Q4_K, Q6_K = 0, 12, 14


class GgufParams(C.Structure):
    _fields_ = [("no_alloc", C.c_bool), ("ctx", C.POINTER(C.c_void_p))]


ReadGguf = C.CFUNCTYPE(C.c_size_t, C.c_void_p, C.c_void_p, C.c_uint64, C.c_size_t)


def verified_model(model_file):
    model_id, repo, revision, filename, size, digest = next(
        row.split() for row in MANIFEST.read_text().splitlines()
        if row.split()[0] == MODEL_ID
    )
    if os.fstat(model_file.fileno()).st_size != int(size):
        raise ValueError(f"{model_id}: byte length does not match the manifest")
    sha = hashlib.sha256()
    for block in iter(lambda: model_file.read(1024 * 1024), b""):
        sha.update(block)
    if sha.hexdigest() != digest:
        raise ValueError(f"{model_id}: SHA-256 does not match the manifest")
    return {"repo": repo, "revision": revision, "filename": filename, "sha256": digest}


@dataclass(frozen=True)
class TensorRows:
    offset: int
    row_bytes: int
    shape: tuple
    dtype: int


class Gguf:
    """Use GGML's reader and dequantizers on one open model file."""

    def __init__(self, model_file, library, torch):
        self.fd = model_file.fileno()
        self.torch = torch
        self.library = C.CDLL(str(library.resolve()))
        for name, args, result in [
            ("gguf_init_from_callback",
             [ReadGguf, C.c_void_p, C.c_size_t, C.c_uint64, GgufParams], C.c_void_p),
            ("gguf_free", [C.c_void_p], None),
            ("gguf_find_key", [C.c_void_p, C.c_char_p], C.c_int64),
            ("gguf_get_kv_type", [C.c_void_p, C.c_int64], C.c_int),
            ("gguf_get_val_u32", [C.c_void_p, C.c_int64], C.c_uint32),
            ("gguf_get_val_f32", [C.c_void_p, C.c_int64], C.c_float),
            ("gguf_get_val_str", [C.c_void_p, C.c_int64], C.c_char_p),
            ("gguf_get_arr_n", [C.c_void_p, C.c_int64], C.c_size_t),
            ("gguf_get_data_offset", [C.c_void_p], C.c_size_t),
            ("gguf_get_n_tensors", [C.c_void_p], C.c_int64),
            ("gguf_get_tensor_ne", [C.c_void_p, C.c_int64], C.POINTER(C.c_int64 * 4)),
            ("gguf_get_tensor_name", [C.c_void_p, C.c_int64], C.c_char_p),
            ("gguf_get_tensor_offset", [C.c_void_p, C.c_int64], C.c_size_t),
            ("gguf_get_tensor_size", [C.c_void_p, C.c_int64], C.c_size_t),
            ("gguf_get_tensor_type", [C.c_void_p, C.c_int64], C.c_int),
            ("dequantize_row_q4_K", [C.c_void_p, C.c_void_p, C.c_int64], None),
            ("dequantize_row_q6_K", [C.c_void_p, C.c_void_p, C.c_int64], None),
        ]:
            function = getattr(self.library, name)
            function.argtypes = args
            function.restype = result

        @ReadGguf
        def read(_userdata, destination, offset, size):
            try:
                payload = os.pread(self.fd, size, offset)
            except OSError:
                return 0
            C.memmove(destination, payload, len(payload))
            return len(payload)

        file_size = os.fstat(self.fd).st_size
        ctx = self.library.gguf_init_from_callback(
            read, None, 1024 * 1024, file_size, GgufParams(True, None)
        )
        if not ctx:
            raise ValueError("GGML could not read the GGUF metadata")
        try:
            self.config = self.read_config(ctx)
            self.tensors = self.read_directory(ctx, file_size)
        finally:
            self.library.gguf_free(ctx)

    def read_config(self, ctx):
        def get(name, kind, function):
            key = self.library.gguf_find_key(ctx, name.encode())
            if key < 0 or self.library.gguf_get_kv_type(ctx, key) != kind:
                raise ValueError(f"missing or unexpected metadata type for {name}")
            return function(ctx, key)

        if get("general.architecture", GGUF_STRING, self.library.gguf_get_val_str) != b"qwen3":
            raise ValueError("the expected architecture is dense Qwen3")
        config = {
            field: get(f"qwen3.{key}", GGUF_U32, self.library.gguf_get_val_u32)
            for field, key in [
                ("hidden", "embedding_length"),
                ("query_heads", "attention.head_count"),
                ("kv_heads", "attention.head_count_kv"),
                ("head_dim", "attention.key_length"),
                ("value_dim", "attention.value_length"),
                ("intermediate", "feed_forward_length"),
                ("layers", "block_count"),
                ("context", "context_length"),
            ]
        }
        for field, key in [
            ("epsilon", "attention.layer_norm_rms_epsilon"),
            ("theta", "rope.freq_base"),
        ]:
            config[field] = get(f"qwen3.{key}", GGUF_F32, self.library.gguf_get_val_f32)
        config["vocab"] = get("tokenizer.ggml.tokens", GGUF_ARRAY, self.library.gguf_get_arr_n)
        return config

    def read_directory(self, ctx, file_size):
        tensors = {}
        data_offset = self.library.gguf_get_data_offset(ctx)
        self.data_offset = data_offset
        for tensor_id in range(self.library.gguf_get_n_tensors(ctx)):
            name = self.library.gguf_get_tensor_name(ctx, tensor_id).decode()
            cols, rows, dim2, dim3 = self.library.gguf_get_tensor_ne(ctx, tensor_id).contents
            dtype = self.library.gguf_get_tensor_type(ctx, tensor_id)
            offset = data_offset + self.library.gguf_get_tensor_offset(ctx, tensor_id)
            size = self.library.gguf_get_tensor_size(ctx, tensor_id)
            if (not cols or not rows or dim2 != 1 or dim3 != 1 or size % rows
                    or offset + size > file_size or name in tensors):
                raise ValueError(f"unexpected GGUF tensor layout for {name}")
            tensors[name] = TensorRows(offset, size // rows, (rows, cols), dtype)
        return tensors

    def read_rows(self, name, first, count, shape):
        tensor = self.tensors.get(name)
        if tensor is None or tensor.shape != shape or not 0 <= first < first + count <= shape[0]:
            raise ValueError(f"unexpected GGUF tensor shape or row range for {name}")
        columns = shape[1]
        size = count * tensor.row_bytes
        payload = os.pread(self.fd, size, tensor.offset + first * tensor.row_bytes)
        if len(payload) != size:
            raise ValueError(f"short GGUF tensor read for {name}")
        decoded = self.torch.empty((count, columns), dtype=self.torch.float32, device="cpu")
        if tensor.dtype == F32 and tensor.row_bytes == columns * 4:
            C.memmove(decoded.data_ptr(), payload, size)
        elif tensor.dtype in (Q4_K, Q6_K) and columns % 256 == 0:
            block_bytes = {Q4_K: 144, Q6_K: 210}[tensor.dtype]
            if tensor.row_bytes != columns // 256 * block_bytes:
                raise ValueError(f"unexpected GGUF block size for {name}")
            decode = {
                Q4_K: self.library.dequantize_row_q4_K,
                Q6_K: self.library.dequantize_row_q6_K,
            }[tensor.dtype]
            decode(payload, decoded.data_ptr(), count * columns)
        else:
            raise ValueError(f"unsupported GGUF tensor encoding for {name}")
        return decoded.to(self.torch.float64)


def forward(torch, model, tokens, captures):
    """CPU F64 forward with GGML-decoded F32 weights widened in row tiles."""
    functional = torch.nn.functional
    cfg = model.config
    hidden = cfg["hidden"]
    vocab = cfg["vocab"]
    q_heads = cfg["query_heads"]
    kv_heads = cfg["kv_heads"]
    head_dim = cfg["head_dim"]
    intermediate = cfg["intermediate"]
    positions = len(tokens)
    if not 1 <= positions <= min(MAX_TOKENS, cfg["context"]) or any(
        token < 0 or token >= vocab for token in tokens
    ):
        raise ValueError("token list must fit the context and use valid vocabulary IDs")
    if not captures or any(layer < 0 or layer >= cfg["layers"] for layer in captures):
        raise ValueError("capture layers must be valid layer indices")
    if (
        min(hidden, q_heads, kv_heads, head_dim, intermediate) < 1
        or q_heads % kv_heads or head_dim % 2 or cfg["value_dim"] != head_dim
    ):
        raise ValueError("unsupported dense Qwen3 geometry")

    def norm(states, tensor_name):
        width = states.shape[-1]
        weights = model.read_rows(tensor_name, 0, 1, (1, width))
        return states * torch.rsqrt(states.square().mean(dim=-1, keepdim=True) + cfg["epsilon"]) * weights

    def project(states, tensor_name, rows):
        columns = states.shape[-1]
        outputs = torch.empty((positions, rows), dtype=torch.float64, device="cpu")
        for first in range(0, rows, MATRIX_TILE_ROWS):
            count = min(MATRIX_TILE_ROWS, rows - first)
            outputs[:, first:first + count] = functional.linear(
                states, model.read_rows(tensor_name, first, count, (rows, columns))
            )
        return outputs

    frequencies = cfg["theta"] ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
    angles = torch.outer(torch.arange(positions, dtype=torch.float64), frequencies).unsqueeze(1)
    angles = torch.cat((angles, angles), dim=-1)
    sin, cos = angles.sin(), angles.cos()

    def rotate(states):
        left, right = states.chunk(2, dim=-1)
        return states * cos + torch.cat((-right, left), dim=-1) * sin

    trace = {}
    with torch.inference_mode():
        states = torch.cat([
            model.read_rows("token_embd.weight", token, 1, (vocab, hidden)) for token in tokens
        ])
        for layer in range(cfg["layers"]):
            def weight(name):
                return f"blk.{layer}.{name}.weight"

            inputs = norm(states, weight("attn_norm"))
            query = project(inputs, weight("attn_q"), q_heads * head_dim)
            key = project(inputs, weight("attn_k"), kv_heads * head_dim)
            value = project(inputs, weight("attn_v"), kv_heads * head_dim)
            query = norm(query.reshape(positions, q_heads, head_dim), weight("attn_q_norm"))
            key = norm(key.reshape(positions, kv_heads, head_dim), weight("attn_k_norm"))
            q_rope, k_rope = rotate(query), rotate(key)
            repeats = q_heads // kv_heads
            values = value.reshape(positions, kv_heads, head_dim).transpose(0, 1)
            attended = functional.scaled_dot_product_attention(
                q_rope.transpose(0, 1),
                k_rope.transpose(0, 1).repeat_interleave(repeats, dim=0),
                values.repeat_interleave(repeats, dim=0),
                is_causal=True,
            )
            attended = attended.transpose(0, 1).reshape(positions, -1)
            attention = project(attended, weight("attn_output"), hidden)
            states = states + attention
            inputs = norm(states, weight("ffn_norm"))
            gate = project(inputs, weight("ffn_gate"), intermediate)
            up = project(inputs, weight("ffn_up"), intermediate)
            states = states + project(functional.silu(gate) * up, weight("ffn_down"), hidden)

            if layer in captures:
                for name, activation in [
                    ("q_norm", query), ("k_norm", key), ("q_rope", q_rope), ("k_rope", k_rope),
                    ("attention", attention), ("residual", states),
                ]:
                    trace[f"{layer:03d}.{name}"] = activation.reshape(positions, -1).tolist()

        states = norm(states, "output_norm.weight")
        trace["final_norm"] = states.tolist()
        logits = project(states, "output.weight", vocab).tolist()
    return {"tokens": tokens, "activations": trace, "logits": logits}


def valid_rows(rows, positions):
    return (
        isinstance(rows, list) and len(rows) == positions
        and isinstance(rows[0], list) and len(rows[0]) > 0
        and all(isinstance(row, list) and len(row) == len(rows[0]) for row in rows)
    )


def errors(name, expected, actual, positions, *, atol, rtol):
    if not valid_rows(expected, positions) or not valid_rows(actual, positions):
        raise ValueError(f"{name}: invalid token-row shape")
    if len(expected[0]) != len(actual[0]):
        raise ValueError(f"{name}: incompatible feature widths")
    max_abs, per_row = 0.0, []
    worst = [0, 0]
    first_outside_bound = None
    for position, (expected_row, actual_row) in enumerate(zip(expected, actual)):
        squares = []
        for column, (reference, candidate) in enumerate(zip(expected_row, actual_row)):
            if not all(type(v) in (int, float) and math.isfinite(v) for v in (reference, candidate)):
                raise ValueError(f"{name}: non-finite or non-numeric value at [{position}, {column}]")
            difference = abs(reference - candidate)
            if first_outside_bound is None and difference > atol + rtol * abs(reference):
                first_outside_bound = [position, column]
            if difference > max_abs:
                max_abs = difference
                worst = [position, column]
            squares.append(difference * difference)
        per_row.append(math.fsum(squares))
    elements = positions * len(expected[0])
    return {"max_abs": max_abs, "rms_abs": math.sqrt(math.fsum(per_row) / elements),
            "worst_index": worst, "first_outside_bound": first_outside_bound}


def compare(expected, actual, activation_atol, logit_atol, top_k, min_overlap, *,
            activation_rtol=0.0, logit_rtol=0.0):
    limits = (activation_atol, logit_atol, activation_rtol, logit_rtol)
    if any(not math.isfinite(limit) or limit < 0 for limit in limits):
        raise ValueError("tolerances must be finite and nonnegative")
    tokens, actual_tokens = expected["tokens"], actual["tokens"]
    if (not isinstance(tokens, list) or not tokens or not isinstance(actual_tokens, list)
            or tokens != actual_tokens or any(type(t) is not int for t in tokens + actual_tokens)):
        raise ValueError("trace token IDs must agree")
    reference = expected["activations"]
    candidate = actual["activations"]
    if not isinstance(reference, dict) or not isinstance(candidate, dict) or not reference:
        raise ValueError("trace activations must be non-empty named matrices")
    if reference.keys() != candidate.keys():
        raise ValueError("trace activation names must agree")
    activations = {
        name: errors(name, rows, candidate[name], len(tokens),
                     atol=activation_atol, rtol=activation_rtol)
        for name, rows in reference.items()
    }
    logit_errors = errors("logits", expected["logits"], actual["logits"], len(tokens),
                          atol=logit_atol, rtol=logit_rtol)
    width = len(expected["logits"][0])
    if not 1 <= top_k <= width or width < 2:
        raise ValueError("top-k must fit the vocabulary, which must contain at least two IDs")

    def ranking(row):
        return heapq.nlargest(max(top_k, 2), range(width), key=lambda index: (row[index], -index))

    rankings = []
    for row, candidate_row in zip(expected["logits"], actual["logits"]):
        ref_top = ranking(row)
        actual_top = ranking(candidate_row)
        rankings.append({
            "expected_argmax": ref_top[0],
            "actual_argmax": actual_top[0],
            "expected_top_two_margin": row[ref_top[0]] - row[ref_top[1]],
            "actual_top_two_margin": candidate_row[actual_top[0]] - candidate_row[actual_top[1]],
            "top_k_overlap": len(set(ref_top[:top_k]).intersection(actual_top[:top_k])),
        })
    failures = [name for name, stats in activations.items() if stats["first_outside_bound"] is not None]
    if logit_errors["first_outside_bound"] is not None:
        failures.append("logits")
    for index, rank in enumerate(rankings):
        if rank["expected_argmax"] != rank["actual_argmax"]:
            failures.append(f"argmax at position {index}")
        if rank["top_k_overlap"] < min_overlap * top_k:
            failures.append(f"top-{top_k} overlap at position {index}")
    return {"passed": not failures, "failures": failures, "tokens": tokens,
            "activation_atol": activation_atol, "logit_atol": logit_atol,
            "activation_rtol": activation_rtol, "logit_rtol": logit_rtol,
            "top_k": top_k, "min_top_k_overlap": min_overlap,
            "activations": activations, "logits": logit_errors, "rankings": rankings}


def integer_list(value):
    try:
        return [int(part) for part in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from error


def nonnegative(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative number")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="capture a CPU trace from the verified manifest model")
    run.add_argument("model", type=Path)
    run.add_argument("--ggml", required=True, type=Path, help="trusted libggml-base 1.4 shared library")
    run.add_argument("--tokens", required=True, type=integer_list)
    run.add_argument("--layers", required=True, type=integer_list)
    run.add_argument("--output", required=True, type=Path)
    check = commands.add_parser("compare", help="check two local traces and emit aggregate JSON")
    check.add_argument("expected", type=Path)
    check.add_argument("actual", type=Path)
    check.add_argument("--activation-atol", required=True, type=nonnegative)
    check.add_argument("--logit-atol", required=True, type=nonnegative)
    check.add_argument("--activation-rtol", type=nonnegative, default=0.0)
    check.add_argument("--logit-rtol", type=nonnegative, default=0.0)
    check.add_argument("--top-k", type=int, default=10)
    check.add_argument("--min-top-k-overlap", type=nonnegative, default=1.0)
    args = parser.parse_args()
    try:
        if args.command == "compare":
            if args.min_top_k_overlap > 1:
                raise ValueError("minimum top-k overlap must lie in [0, 1]")
            with args.expected.open() as reference, args.actual.open() as candidate:
                result = compare(json.load(reference), json.load(candidate),
                                 args.activation_atol, args.logit_atol,
                                 args.top_k, args.min_top_k_overlap,
                                 activation_rtol=args.activation_rtol, logit_rtol=args.logit_rtol)
            print(json.dumps(result, allow_nan=False, indent=2))
            return 0 if result["passed"] else 1

        import torch

        torch.set_num_threads(1)
        with args.model.open("rb") as model_file:
            verified = verified_model(model_file)
            model = Gguf(model_file, args.ggml, torch)
            trace = forward(torch, model, args.tokens, set(args.layers))
        # Exclusive creation keeps an input file or a prior local trace from being overwritten.
        with args.output.open("x") as output:
            json.dump(trace, output, allow_nan=False, separators=(",", ":"))
            output.write("\n")
        print(json.dumps({"verified_model": verified, "torch": str(torch.__version__)}))
    except (AttributeError, ImportError, KeyError, OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
