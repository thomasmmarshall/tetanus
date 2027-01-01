"""Exercise a replacement tokenizer with independently assigned byte pieces."""
import json
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import Mock

from live.token_parity import verify


REPLAY = json.loads(Path(__file__).with_name("replay.json").read_text())
PIECES = {v: k.encode() for k, v in REPLAY["pieces"].items()}
PIECES.update({20: b"<|", 21: b"im_end", 22: b"|>", 23: b"</", 24: b"think>",
               25: b" ", 26: b"\r", 27: "é".encode(), 28: b"e", 29: "\u0301".encode(),
               30: b"AB"})


class Synthetic:
    vocab_size = 151936

    def encode(self, raw, *, add_special, apply_template, parse_special):
        if add_special or apply_template:
            raise ValueError("unexpected automatic decoration")
        ids = []
        while raw:
            token = next(i for i, piece in PIECES.items()
                         if (parse_special or i < 151643) and raw.startswith(piece))
            ids.append(token)
            raw = raw[len(PIECES[token]):]
        return ids

    def decode(self, ids, *, render_special):
        return b"".join(PIECES[i] for i in ids if render_special or i < 151643)

    def eog_mask(self):
        mask = bytearray(self.vocab_size)
        for token in REPLAY["eog"]:
            mask[token] = 1
        return bytes(mask)


class TokenParity(TestCase):
    def test_exact(self):
        verify(Synthetic())

    def test_replay_alignment(self):
        data = json.loads(Path(__file__).with_name("token-probes.json").read_text())
        self.assertIs(data["apply_template"], False)
        self.assertIs(data["add_special"], False)
        self.assertEqual(data["eog"], REPLAY["eog"])
        prompts = [ids for _, _, ids in data["probes"][:2]]
        self.assertEqual(prompts, [REPLAY["prompts"][m] for m in ("instruct", "thinking")])
        self.assertEqual(data["terminated"], [[label + "<|im_end|>", ids + [151645]]
                                              for label, ids in REPLAY["labels"].items()])

    def test_encoding(self):
        for raw, ids in [(b"AB", [30]), (b"A", [5.0]), (b"C", [0, 8]),
                         (b"</think>", [23, 24]), ("e\u0301".encode(), [27])]:
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "token IDs"):
                candidate = Synthetic()
                encode = candidate.encode
                candidate.encode = lambda text, **kw: ids if text == raw else encode(text, **kw)
                verify(candidate)

    def test_decode(self):
        for target in [(5, 7, 151645), (25, 5, 26, 11), (151668,)]:
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "decoded"):
                candidate = Synthetic()
                decode = candidate.decode
                candidate.decode = lambda ids, **kw: b"" if ids == target else decode(ids, **kw)
                verify(candidate)

    def test_mask(self):
        mask = Synthetic().eog_mask()
        for i, flag in [(0, 1), (151643, 0), (151645, 0), (151668, 1), (151935, 2)]:
            with self.subTest(i=i), self.assertRaisesRegex(ValueError, f"ID {i}$"):
                candidate = Synthetic()
                candidate.eog_mask = Mock(return_value=mask[:i] + bytes([flag]) + mask[i+1:])
                verify(candidate)
        for invalid in (mask[:-1], mask + bytes(1), bytearray(mask)):
            with self.assertRaisesRegex(ValueError, "invalid EOG"):
                candidate = Synthetic()
                candidate.eog_mask = Mock(return_value=invalid)
                verify(candidate)
        candidate = Synthetic()
        candidate.vocab_size -= 1
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            verify(candidate)


if __name__ == "__main__":
    main()
