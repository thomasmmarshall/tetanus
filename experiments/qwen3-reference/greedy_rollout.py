"""Observe three greedy Metal selections against a frozen full-prefix F64 oracle."""
from dataclasses import dataclass
from functools import partial
import hashlib
import json
import sys

import all_layers
import first_token
import greedy_oracle
from layer_compare import PRECISION, _unique_fields
from layer_sequence_compare import _partition
import sequence_observation


TEST = "inspect::joined_zero::observed_greedy_rollout"


@dataclass(frozen=True)
class Archives:
    model: dict
    hashes: dict
    reference: list
    expected: tuple


def winner(logits):
    # Lowest token ID wins a tie, including a tie after restoring F32 bits.
    return max(range(len(logits)), key=logits.__getitem__)


def load_archives(receipt, digest):
    rows = greedy_oracle.load_frozen(receipt, digest)
    expected = tuple(winner(row["logits"]) for row in rows)
    return Archives(first_token.pin(), {"receipt_sha256": digest}, rows, expected)


def compare(archives, metal_path):
    raw = metal_path.read_bytes()
    data = json.loads(raw, object_pairs_hook=_unique_fields)
    if not isinstance(data, dict) or data.keys() != {"trace", "selected"}:
        raise ValueError("expected a rollout trace and selected IDs")
    selected = data["selected"]
    if (not isinstance(selected, list) or len(selected) != 3
            or any(type(token) is not int for token in selected)):
        raise ValueError("expected three integer selections")
    tokens = [0, *selected[:2]]
    rows = [{} for _ in tokens]
    for name, index, row in _partition("rollout", data["trace"], archives.model, tokens):
        rows[index][name] = row
    positions = []
    for i, row in enumerate(rows):
        actual = winner(row["logits"])
        if actual != selected[i] or actual != archives.expected[i]:
            raise ValueError(f"selection divergence at step {i}: F32 {actual}, "
                             f"worker {selected[i]}, oracle {archives.expected[i]}")
        positions.append(dict(position=i, token=tokens[i], selected=actual,
                              metal_vs_f64=first_token.diagnostics(row, archives.reference[i])))
    return dict(parity="Unchecked", model=archives.model, precision=PRECISION,
                hashes=dict(archives.hashes, metal_trace_sha256=hashlib.sha256(raw).hexdigest()),
                selected=selected, positions=positions)


def main():
    case = dict(initial_token=0, positions=[0, 1, 2], partitions=["1+1+1"],
                pool=False, monitor_mode="correctness")
    observe = partial(sequence_observation.observe,
                      validate_phases=sequence_observation.phase_v1.validate_rollout)
    all_layers.capture(__doc__, TEST, "TETANUS_ROLLOUT", sys.modules[__name__],
                       case, require_cpu=False, build_timeout=120, worker_timeout=420,
                       observer=observe, frozen_receipt=True)


if __name__ == "__main__":
    main()
