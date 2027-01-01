"""Offline three-position Metal comparisons against the pinned F64 archive."""

from dataclasses import dataclass
import hashlib
import json
import struct

from block_sequence import PARTITIONS, TOKENS
from block_zero import f32_row
from first_token import WIDTHS, checked_row, diagnostics, pin
from layer_compare import PRECISION, RECEIPT, _unique_fields
from run_gguf import ACTIVATION_WIDTHS, validate_registered_trace


@dataclass(frozen=True)
class Archives:
    model: dict
    hashes: dict
    reference: dict


def load_archives(reference_path, verification_path):
    """Bind every calibration position to the exact archived files."""
    model = pin()
    receipt = json.loads(RECEIPT.read_bytes())
    if (receipt["model"] != model or receipt["row_widths"] != WIDTHS
            or receipt["reference_precision"] != "f64"):
        raise ValueError("wrong reference receipt")
    raw = reference_path.read_bytes()
    proof = verification_path.read_bytes()
    hashes = dict(reference_trace_sha256=hashlib.sha256(raw).hexdigest(),
                  reference_verification_sha256=hashlib.sha256(proof).hexdigest())
    if any(receipt[key] != digest for key, digest in hashes.items()):
        raise ValueError("reference archive digest mismatch")
    verified = json.loads(proof)
    identity = {key: model[key] for key in ("repo", "revision", "filename", "sha256")}
    if (not isinstance(verified, dict) or verified.get("verified_model") != identity
            or verified.get("torch") != receipt["reference_torch"]):
        raise ValueError("wrong reference verification")
    trace = validate_registered_trace(json.loads(raw), "calibration", reference_path.name)
    matrices = dict(trace["activations"], logits=trace["logits"])
    for name, width in dict(ACTIVATION_WIDTHS, logits=WIDTHS["logits"]).items():
        for row in matrices[name]:
            checked_row(name, [row], width)
    return Archives(model, hashes, {name: matrices[name] for name in WIDTHS})


def _partition(label, trace, model, tokens=TOKENS):
    keys = {"tokens", "precision", "model_sha256", "activations", "logits"}
    if (not isinstance(trace, dict) or trace.keys() != keys or trace["tokens"] != list(tokens)
            or any(type(t) is not int for t in trace["tokens"])
            or trace["precision"] != PRECISION or trace["model_sha256"] != model["sha256"]):
        raise ValueError(f"{label}: unexpected sequence metadata")
    activations = trace["activations"]
    if not isinstance(activations, dict) or activations.keys() != WIDTHS.keys() - {"logits"}:
        raise ValueError(f"{label}: wrong activation set")
    matrices = dict(activations, logits=trace["logits"])
    for name, width in WIDTHS.items():
        rows = matrices[name]
        if not isinstance(rows, list) or len(rows) != len(tokens):
            raise ValueError(f"{label}.{name}: wrong row count")
        for i, row in enumerate(rows):
            yield name, i, f32_row(row, width, f"{label}.{name}[{i}]")


def compare(archives, metal_path):
    raw = metal_path.read_bytes()
    # JSON's integer spelling -0 must not lose its sign before binary comparison.
    traces = json.loads(raw, object_pairs_hook=_unique_fields,
                        parse_int=lambda value: -0.0 if value == "-0" else int(value))
    if not isinstance(traces, dict) or traces.keys() != set(PARTITIONS):
        raise ValueError("expected exactly the four registered partitions")
    baseline = [{} for _ in TOKENS]
    for label in PARTITIONS:
        for name, i, row in _partition(label, traces[label], archives.model):
            if label == "3":
                baseline[i][name] = row
                continue
            for j, (x, y) in enumerate(zip(row, baseline[i][name])):
                if struct.pack("<f", x) != struct.pack("<f", y):
                    raise ValueError(f"{label}.{name}[{i}][{j}]: F32 bits differ from 3")
    positions = []
    for i, token in enumerate(TOKENS):
        reference = {name: rows[i] for name, rows in archives.reference.items()}
        positions.append(dict(position=i, token=token,
                              metal_vs_f64=diagnostics(baseline[i], reference)))
    return dict(parity="Unchecked", model=archives.model, precision=PRECISION,
                hashes=dict(archives.hashes, metal_trace_sha256=hashlib.sha256(raw).hexdigest()),
                positions=positions)
