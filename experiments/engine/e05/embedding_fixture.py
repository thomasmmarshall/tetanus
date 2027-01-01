"""Build the synthetic E05 embedding fixture with independent GGML rows."""

import argparse
import ctypes
import hashlib
import math
from pathlib import Path
import struct

from float_calibration import BLOCK_BYTES, Q4K, Q6K, SplitMix64, load_decoders, packed_block

VOCAB = 43
IDS = (0, 41, 42)
LAYOUTS = ((512, 1), (2048, 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new local synthetic archive")
    args = parser.parse_args()
    decoders = load_decoders()
    archive = bytearray(b"E05EMBV1")
    for kind in (Q4K, Q6K):
        decode = decoders[kind]
        for columns, gap in LAYOUTS:
            blocks = columns // 256
            row_bytes = blocks * BLOCK_BYTES[kind]
            stride = row_bytes + gap
            rng = SplitMix64(11 ^ (kind << 56) ^ columns)
            packed = bytearray()
            for row in range(VOCAB):
                for block in range(blocks):
                    packed.extend(packed_block(rng, kind, row, block, blocks, False))
                if row + 1 != VOCAB:
                    packed.extend(b"\xa5" * gap)
            if len(packed) != (VOCAB - 1) * stride + row_bytes:
                raise ValueError("incorrect packed table length")
            archive.extend(struct.pack("<4I", kind, VOCAB, columns, stride))
            archive.extend(packed)
            refs = []
            for token in IDS:
                start = token * stride
                encoded = ctypes.create_string_buffer(bytes(packed[start:start + row_bytes]))
                decoded = (ctypes.c_float * columns)()
                decode(encoded, decoded, columns)
                if not all(map(math.isfinite, decoded)):
                    raise ValueError("nonfinite synthetic embedding")
                row = struct.pack(f"<{columns}f", *decoded)
                refs.append(row)
                archive.extend(row)
            if len(set(refs)) != len(IDS):
                raise ValueError("embedding controls must distinguish every selected token")
    with args.output.open("xb") as stream:
        stream.write(archive)
    print(f"{len(archive)} bytes, SHA-256 {hashlib.sha256(archive).hexdigest()}")


if __name__ == "__main__":
    main()
