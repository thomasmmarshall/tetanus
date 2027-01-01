"""Generate the frozen E05 calibration archive from synthetic GGUF rows."""

import argparse
import ctypes
import hashlib
import math
from pathlib import Path
import struct

GGML = Path("/opt/homebrew/Cellar/ggml/1.4.0/lib/libggml-base.1.4.0.dylib")
GGML_SHA256 = "c4c89acdfe0aa6bd4fddc01002b5d3a67b01758e32b0c1c1c5c794b9cfced624"
SEED = 17
MASK = (1 << 64) - 1
ROWS = 7
Q4K, Q6K = 12, 14
MIXED, NEAR_CANCEL, CANCEL, ZERO = range(4)
BLOCK_BYTES = {Q4K: 144, Q6K: 210}


class SplitMix64:
    def __init__(self, seed):
        self.state = seed

    def next(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK
        word = self.state
        word = ((word ^ (word >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        word = ((word ^ (word >> 27)) * 0x94D049BB133111EB) & MASK
        return word ^ (word >> 31)


def descriptors():
    for kind in (Q4K, Q6K):
        for blocks in (1, 2, 3, 5, 8, 24):
            for gap in (0, 1, 17):
                for mode in (MIXED, NEAR_CANCEL):
                    yield kind, blocks, gap, mode
        yield kind, 3, 17, CANCEL
        yield kind, 3, 17, ZERO


def activation_bits(rng, columns, mode):
    def positive():
        word = rng.next()
        return ((119 + ((word >> 23) % 17)) << 23) | (word & 0x7FFFFF)

    if mode == ZERO:
        return [0] * columns
    if mode == MIXED:
        return [positive() | ((i & 1) << 31) for i in range(columns)]
    bits = []
    for _ in range(columns // 2):
        magnitude = positive()
        bits.extend([magnitude, magnitude | 0x80000000])
    if mode == NEAR_CANCEL:
        bits[-1] += 1
    return bits


def half_scale(rng):
    word = rng.next()
    return ((3 + ((word >> 10) % 15)) << 10) | (word & 1023)


def packed_block(rng, kind, row, block, blocks, paired):
    scale = half_scale(rng)
    if block == 0 and row in (0, 1):
        scale = [0x0001, 0x7BFF][row]
    if kind == Q6K and row % 2:
        scale |= 0x8000
    code_mask = 15 if kind == Q4K else 63
    if paired:
        pairs = [rng.next() & code_mask for _ in range(128)]
        codes = [code for pair in pairs for code in (pair, pair)]
    else:
        codes = [rng.next() & code_mask for _ in range(256)]
        codes[:2] = [0, code_mask]
    if paired and block + 1 == blocks:
        codes[-2:] = [code_mask, code_mask]

    if kind == Q4K:
        scales = [rng.next() & 63 for _ in range(8)]
        minima = [rng.next() & 63 for _ in range(8)]
        scales[:2] = [0, 63]
        minima[:2] = [0, 63]
        if paired and block + 1 == blocks:
            scales[-1], minima[-1] = 63, 0
        scale_bytes = bytearray(12)
        for i in range(4):
            lo_s, hi_s = scales[i], scales[i + 4]
            lo_m, hi_m = minima[i], minima[i + 4]
            scale_bytes[i] = lo_s + hi_s // 16 * 64
            scale_bytes[i + 4] = lo_m + hi_m // 16 * 64
            scale_bytes[i + 8] = hi_s % 16 + hi_m % 16 * 16
        planes = bytearray()
        for start in range(0, 256, 64):
            planes.extend(a + 16 * b for a, b in zip(codes[start:start + 32],
                                                      codes[start + 32:start + 64]))
        return struct.pack("<HH", scale, half_scale(rng)) + scale_bytes + planes

    scales = [(rng.next() & 255) - 128 for _ in range(16)]
    scales[:2] = [-128, 127]
    if paired and block + 1 == blocks:
        scales[-1] = 127
    low_plane, high_plane = bytearray(), bytearray()
    for start in (0, 128):
        a, b, c, d = [codes[start + i:start + i + 32] for i in (0, 32, 64, 96)]
        low_plane.extend(x % 16 + 16 * (y % 16) for x, y in zip(a, c))
        low_plane.extend(x % 16 + 16 * (y % 16) for x, y in zip(b, d))
        high_plane.extend(x // 16 + 4 * (y // 16) + 16 * (z // 16) + 64 * (w // 16)
                          for x, y, z, w in zip(a, b, c, d))
    return low_plane + high_plane + struct.pack("<16bH", *scales, scale)


def row_oracle(decoded, inputs, mode):
    if len(decoded) != len(inputs) or not all(map(math.isfinite, decoded)):
        raise ValueError("invalid GGML row")
    if mode in (NEAR_CANCEL, CANCEL):
        if decoded[::2] != decoded[1::2] or decoded[-1] == 0.0:
            raise ValueError("serialized cancellation coefficients do not match")
        paired = inputs if mode == CANCEL else inputs[:-2]
        if any(a != -b for a, b in zip(paired[::2], paired[1::2])):
            raise ValueError("serialized cancellation activations do not match")
        if mode == NEAR_CANCEL:
            last = struct.unpack("<I", struct.pack("<f", -inputs[-1]))[0]
            prior = struct.unpack("<I", struct.pack("<f", inputs[-2]))[0]
            if last != prior + 1:
                raise ValueError("serialized last activation is not one ULP apart")
    products = [w * x for w, x in zip(decoded, inputs)]
    reference = math.fsum(products)
    magnitude = math.fsum(map(abs, products))
    if mode == ZERO and (reference != 0.0 or magnitude != 0.0):
        raise ValueError("nonzero zero-input control")
    if mode == CANCEL and (reference != 0.0 or magnitude == 0.0):
        raise ValueError("invalid exact-cancellation control")
    if mode == NEAR_CANCEL and not 0.0 < abs(reference) <= 2.0 ** -23 * magnitude:
        raise ValueError("invalid near-cancellation control")
    return reference, magnitude


def load_decoders():
    if GGML.resolve(strict=True) != GGML or (
        hashlib.sha256(GGML.read_bytes()).hexdigest() != GGML_SHA256
    ):
        raise ValueError("unexpected GGML local library path or digest")
    lib = ctypes.CDLL(str(GGML))
    decoders = {Q4K: lib.dequantize_row_q4_K, Q6K: lib.dequantize_row_q6_K}
    for decoder in decoders.values():
        decoder.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        decoder.restype = None
    return decoders


def serialize_case(decoder, kind, blocks, gap, mode):
    rng = SplitMix64(SEED ^ (kind << 56) ^ (mode << 48) ^ (blocks << 32) ^ (gap << 24))
    columns = 256 * blocks
    payload = blocks * BLOCK_BYTES[kind]
    stride = payload + gap
    packed = bytearray()
    expanded = bytearray()
    references = bytearray()
    paired = mode in (NEAR_CANCEL, CANCEL)
    input_bytes = struct.pack(f"<{columns}I", *activation_bits(rng, columns, mode))
    inputs = struct.unpack(f"<{columns}f", input_bytes)
    for row in range(ROWS):
        row_bytes = b"".join(packed_block(rng, kind, row, block, blocks, paired)
                             for block in range(blocks))
        if len(row_bytes) != payload:
            raise ValueError("incorrect packed row length")
        packed.extend(row_bytes)
        if row + 1 != ROWS:
            packed.extend(b"\xa5" * gap)

    # Read the actual serialized rows back across the declared stride.
    for row in range(ROWS):
        encoded = ctypes.create_string_buffer(bytes(packed[row * stride:row * stride + payload]))
        decoded = (ctypes.c_float * columns)()
        decoder(encoded, decoded, columns)
        values = list(decoded)
        expanded.extend(struct.pack(f"<{columns}f", *values))
        references.extend(struct.pack("<dd", *row_oracle(values, inputs, mode)))
    return b"".join((struct.pack("<5I", kind, ROWS, columns, stride, mode),
                     packed, input_bytes, expanded, references))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new local synthetic archive")
    args = parser.parse_args()
    decoders = load_decoders()
    cases = list(descriptors())
    archive = bytearray(b"E05F32V1")
    archive.extend(struct.pack("<I", len(cases)))
    for kind, blocks, gap, mode in cases:
        archive.extend(serialize_case(decoders[kind], kind, blocks, gap, mode))
    with args.output.open("xb") as stream:
        stream.write(archive)
    print(f"{len(cases)} cases, {len(archive)} bytes, SHA-256 {hashlib.sha256(archive).hexdigest()}")


if __name__ == "__main__":
    main()
