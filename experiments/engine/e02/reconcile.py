"""Compare the pinned E02 execution inventory with the independent GGML directory."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/qwen3-reference"))
from gguf_oracle import Gguf, MANIFEST, MODEL_ID, verified_model

LAYOUTS = {0: ("F32", 1, 4, 0), 12: ("Q4_K", 256, 144, 16),
           14: ("Q6_K", 256, 210, 18)}
FIELDS = (
    "logical_tensor stored_tensor component access shape_ggml_order dtype "
    "block_elements block_bytes scale_bytes_per_block row_bytes file_offset_bytes "
    "source_payload_bytes logical_bytes_no_logits logical_bytes_with_logits"
).split()
COMPONENT_FIELDS = ["component", "logical_bytes_no_logits", "logical_bytes_with_logits"]


def compare(report, directory, data_offset, file_bytes, kv_elements):
    summary, table, totals = report.strip().split("\n\n")
    summary = dict(line.split("\t") for line in summary.splitlines())
    payload = gaps = 0
    end = data_offset
    for tensor in sorted(directory.values(), key=lambda tensor: tensor.offset):
        if tensor.offset < end:
            raise ValueError("overlapping GGML ranges")
        gaps += tensor.offset - end
        size = tensor.row_bytes * tensor.shape[0]
        payload += size
        end = tensor.offset + size

    expected = {
        "model": MODEL_ID,
        "file_bytes": str(file_bytes),
        "tensor_payload_bytes": str(payload),
        "inter_tensor_and_leading_data_gap_bytes": str(gaps),
        "trailing_bytes": str(file_bytes - end),
        "kv_state_elements_per_cached_token": str(kv_elements),
    }
    header = int(summary.pop("header_and_directory_bytes"))
    alignment = int(summary.pop("header_alignment_bytes"))
    if header < 24 or alignment < 0 or header + alignment != data_offset or summary != expected:
        raise ValueError("execution summary disagrees with GGML directory")

    logical_names = set(directory) | {"output.weight"}
    components = defaultdict(lambda: [0, 0])
    rows = [line.split("\t") for line in table.splitlines()]
    if rows.pop(0) != FIELDS:
        raise ValueError("unexpected execution table fields")
    for row in rows:
        name = row[0]
        if name not in logical_names:
            raise ValueError(f"unexpected or duplicate execution tensor {name}")
        logical_names.remove(name)
        source = "token_embd.weight" if name == "output.weight" and name not in directory else name
        tensor = directory[source]
        height, width = tensor.shape
        dtype, block_elements, block_bytes, scale_bytes = LAYOUTS[tensor.dtype]
        size = height * tensor.row_bytes
        if name == "token_embd.weight":
            component, access, before, after = "embeddings", "selected_row", tensor.row_bytes, tensor.row_bytes
        elif name == "output.weight":
            component, access, before, after = "output", "logits_only", 0, size
        elif name == "output_norm.weight":
            component, access, before, after = "normalization", "logits_only", 0, size
        else:
            role = name.split(".")[2]
            component = ("normalization" if role.endswith("_norm")
                         else "attention" if role.startswith("attn_") else "feed_forward")
            access, before, after = "full", size, size
        shape = str(width) if component == "normalization" else f"{width}x{height}"
        wanted = [name, source, component, access, shape, dtype, block_elements, block_bytes,
                  scale_bytes, tensor.row_bytes, tensor.offset, size, before, after]
        if row != list(map(str, wanted)):
            raise ValueError(f"execution row disagrees with GGML for {name}")
        components[component][0] += before
        components[component][1] += after
    if logical_names:
        raise ValueError(f"missing execution tensors: {sorted(logical_names)}")
    components["total"] = [sum(pair[i] for pair in components.values()) for i in range(2)]
    actual = [line.split("\t") for line in totals.splitlines()]
    wanted = [[name, *map(str, pair)] for name, pair in components.items()]
    if actual.pop(0) != COMPONENT_FIELDS or sorted(actual) != sorted(wanted):
        raise ValueError("component totals disagree with GGML-derived counts")
    return {"physical_tensors": len(directory), "payload_bytes": payload,
            "file_bytes": file_bytes, "kv_elements": kv_elements,
            "logical_bytes_by_component": dict(components)}


def validate_pinned(result, directory):
    for key, expected in [("physical_tensors", 311), ("payload_bytes", 1_276_487_680)]:
        if result[key] != expected:
            raise ValueError(f"pinned {key}: expected {expected}, got {result[key]}")
    if "output.weight" not in directory:
        raise ValueError("pinned directory is missing explicit output.weight")
    return {**result, "output_source": "output.weight"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--ggml", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    args = parser.parse_args()
    filename = next(row.split()[3] for row in MANIFEST.read_text().splitlines()
                    if row.split()[0] == MODEL_ID)
    models = args.models.resolve()
    with (models / filename).open("rb") as model:
        identity = verified_model(model)
        file_bytes = os.fstat(model.fileno()).st_size
        oracle = Gguf(model, args.ggml, torch=None)
        report = subprocess.check_output(
            [args.binary.resolve(), "inspect", MODEL_ID, "--execution"], text=True,
            env={**os.environ, "TETANUS_MODELS_DIR": str(models)},
        )
    config = oracle.config
    result = compare(report, oracle.tensors, oracle.data_offset, file_bytes,
                     2 * config["layers"] * config["kv_heads"] * config["head_dim"])
    result = validate_pinned(result, oracle.tensors)
    print(json.dumps({"model": identity, **result}, sort_keys=True, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f"E02 reconciliation failed: {error}")
