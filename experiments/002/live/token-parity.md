# Synthetic tokenizer and termination controls

Hypothesis: an independent tokenizer bridge can preserve exact ID sequences,
decoded UTF-8 and all stop flags before the generation loop. Require zero
differences across every probe and all 151936 positions. Stop before
generation on the first mismatch, missing result or malformed field.
Run `PYTHONPATH=experiments/002 python3 -B -m live.test_token_parity` from root.

Use token-probes.json in order. Each row gives text, parse_special and
expected IDs. Always disable automatic special tokens. Encode the entire
string once, decode with control text visible and preserve bytes, including
the final newline. The two rendered prompts and three labels share IDs
with replay.json. Additional synthetic pieces distinguish composed and
decomposed text, leading spaces, CRLF and literal versus parsed delimiters.
For each label separately decode its path plus 151645. Require the label
followed by exactly one visible end marker.

The offline comparator accepts observed ID sequences, decoded bytes and
terminated label bytes in probe order. Supply a dense byte per vocabulary
ID in ascending order, 0 for ordinary and 1 for EOG. Obtain it independently
from the candidate. Never infer stop flags from the prompt or sparse scores.
Reject extra or missing flags even for IDs absent from all prompts.

These invented pieces and stop IDs are only for software tests. Never use
them as the expected vocabulary of a checkpoint. Real verification still
needs separate pinned reference exports per checkpoint, template and artifact
verification and approved dispatch. No changes to study execution or scoring.
