"""Independent offline checker for synthetic native vocabulary observations."""
import json
from pathlib import Path


def verify(candidate):
    """Check one fresh tokenizer bridge. Never open a model or generation context."""
    data = json.loads(Path(__file__).with_name("token-probes.json").read_text())
    if type(candidate.vocab_size) is not int or candidate.vocab_size != data["vocab_size"]:
        raise ValueError("wrong vocabulary size")
    for index, (text, special, expected) in enumerate(data["probes"]):
        ids = list(candidate.encode(text.encode(), add_special=data["add_special"],
                                    apply_template=data["apply_template"], parse_special=special))
        if any(type(i) is not int for i in ids) or ids != expected:
            raise ValueError(f"token IDs differ at probe {index}")
        check_bytes(candidate, ids, text)
    for text, ids in data["terminated"]:
        check_bytes(candidate, ids, text)
    mask = candidate.eog_mask()
    if type(mask) is not bytes or len(mask) != data["vocab_size"]:
        raise ValueError("invalid EOG mask")
    for token, flag in enumerate(mask):
        if flag != (token in data["eog"]):
            raise ValueError(f"EOG mismatch at ID {token}")


def check_bytes(candidate, ids, text):
    actual = candidate.decode(tuple(ids), render_special=True)
    if type(actual) is not bytes or actual != text.encode():
        raise ValueError("decoded bytes differ")
