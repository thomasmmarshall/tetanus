"""Offline first-position comparisons against the archived CPU and F64 rows."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import first_token

RECEIPT = Path(__file__).with_name("first-token-aggregates.json")
PRECISION = "metal-f32-f16-kv"
# Midpoint from max finite to the next exponent, ties round to infinity.
F32_OVERFLOW = float.fromhex("0x1.ffffffp127")


@dataclass(frozen=True)
class Archives:
    model: dict
    hashes: dict
    cpu: dict
    reference: dict
    replay: dict


def load_archives(cpu_path, reference_path, verification_path):
    """Verify the bytes actually parsed, before any candidate is requested."""
    model = first_token.pin()
    receipt = json.loads(RECEIPT.read_bytes())
    if receipt["model"] != model or receipt["row_widths"] != first_token.WIDTHS:
        raise ValueError("archived receipt differs from the registered model or widths")
    raw = cpu_path.read_bytes()
    cpu_sha = hashlib.sha256(raw).hexdigest()
    if cpu_sha != receipt["candidate_trace_sha256"]:
        raise ValueError("CPU archive digest mismatch")
    cpu = first_token.validated_rows(json.loads(raw), model)
    reference, digests = first_token.reference_rows(reference_path, verification_path, model)
    hashes = dict(cpu_trace_sha256=cpu_sha, reference_trace_sha256=digests["reference_sha256"],
                  reference_verification_sha256=digests["reference_verification_sha256"])
    if any(hashes[key] != receipt[key]
           for key in ("reference_trace_sha256", "reference_verification_sha256")):
        raise ValueError("reference archive digest mismatch")
    replay = first_token.diagnostics(cpu, reference)
    if replay != receipt["diagnostics"]:
        raise ValueError("CPU replay differs from the archived diagnostics")
    return Archives(model, hashes, cpu, reference, replay)


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate candidate JSON field")
    return fields


def compare(archives, metal_path):
    """Report the same decimal JSON diagnostics as the CPU receipt."""
    raw = metal_path.read_bytes()
    trace = json.loads(raw, object_pairs_hook=_unique_fields)
    metal = first_token.validated_rows(trace, archives.model, precision=PRECISION)
    if any(abs(x) >= F32_OVERFLOW
           for row in metal.values() for x in row):
        raise ValueError("candidate outside finite F32 range")
    return dict(parity="Unchecked", model=archives.model, precision=PRECISION,
                hashes=dict(archives.hashes, metal_trace_sha256=hashlib.sha256(raw).hexdigest()),
                cpu_vs_f64=archives.replay,
                metal_vs_cpu=first_token.diagnostics(metal, archives.cpu),
                metal_vs_f64=first_token.diagnostics(metal, archives.reference))
