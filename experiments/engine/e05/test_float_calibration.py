import hashlib
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import float_calibration as fixture


class FixedWords:
    def __init__(self, words):
        self.words = iter(words)

    def next(self):
        return next(self.words)


def flipped(block, offset, bit):
    changed = bytearray(block)
    changed[offset] ^= bit
    return changed


class FloatCalibrationTests(unittest.TestCase):
    def test_frozen_schedule_and_splitmix_stream(self):
        cases = list(fixture.descriptors())
        self.assertEqual(len(cases), 76)
        self.assertEqual(len(set(cases)), len(cases))
        self.assertEqual({key[0] for key in cases}, {12, 14})
        self.assertEqual({key[1] for key in cases}, {1, 2, 3, 5, 8, 24})
        self.assertEqual({key[2] for key in cases}, {0, 1, 17})
        self.assertEqual(fixture.SEED, 17)
        self.assertEqual(fixture.SplitMix64(17).next(), 0x808475F02EE37363)

    def test_calculation_checks_serialized_cancellation_and_zero(self):
        values = [1.0, 1.0, -8.0, -8.0]
        cancel = [0.25, -0.25, 1.0, -1.0]
        near = cancel[:3] + [struct.unpack("<f", struct.pack("<I", 0xBF800001))[0]]
        self.assertEqual(fixture.row_oracle(values, cancel, fixture.CANCEL), (0.0, 16.5))
        self.assertEqual(fixture.row_oracle(values, near, fixture.NEAR_CANCEL)[0], 2.0 ** -20)
        self.assertEqual(fixture.row_oracle(values, [0.0] * 4, fixture.ZERO), (0.0, 0.0))
        with self.assertRaisesRegex(ValueError, "coefficients"):
            fixture.row_oracle([1.0, 0.0, -8.0, -8.0], cancel, fixture.CANCEL)
        with self.assertRaisesRegex(ValueError, "one ULP"):
            fixture.row_oracle(values, cancel, fixture.NEAR_CANCEL)
        with self.assertRaisesRegex(ValueError, "invalid GGML row"):
            fixture.row_oracle([float("nan")] * 4, cancel, fixture.CANCEL)

    def test_scale_and_sign_extremes_survive_packing(self):
        for kind, scale_offset in ((fixture.Q4K, 0), (fixture.Q6K, 208)):
            blocks = [fixture.packed_block(fixture.SplitMix64(17), kind, row, 0, 1, False)
                      for row in (0, 1)]
            self.assertEqual(struct.unpack_from("<H", blocks[0], scale_offset)[0], 0x0001)
            max_scale = 0x7BFF | (0x8000 if kind == fixture.Q6K else 0)
            self.assertEqual(struct.unpack_from("<H", blocks[1], scale_offset)[0], max_scale)
            if kind == fixture.Q4K:
                self.assertEqual((blocks[0][4] & 63, blocks[0][5] & 63), (0, 63))
            else:
                self.assertEqual(struct.unpack_from("<2b", blocks[0], 192), (-128, 127))

    def test_q4_late_scale_and_minimum_high_bits(self):
        # d=1, all ordinary codes 13, s=45, m=50, dmin=1/2.
        words = FixedWords([12 << 10] + [13] * 256 + [45] * 8 + [50] * 8 + [11 << 10])
        packed = fixture.packed_block(words, fixture.Q4K, 2, 0, 1, False)

        def probes(block):
            d, dmin = struct.unpack_from("<ee", block)
            # Literal lanes 96 (early group 3) and 128 (late group 4).
            before = d * (block[7] & 63) * (block[48] >> 4) - dmin * (block[11] & 63)
            scale = (block[12] & 15) + 16 * (block[4] >> 6)
            minimum = (block[12] >> 4) + 16 * (block[8] >> 6)
            return before, d * scale * (block[80] & 15) - dmin * minimum

        self.assertEqual(probes(packed), (560.0, 560.0))
        self.assertEqual(probes(flipped(packed, 4, 0x80)), (560.0, 144.0))
        self.assertEqual(probes(flipped(packed, 8, 0x80)), (560.0, 576.0))

    def test_q6_high_plane_and_signed_scale_bits(self):
        # d=1, ordinary raw codes 45 (= 13 after centering), signed scales -83.
        words = FixedWords([12 << 10] + [45] * (256 + 16))
        packed = fixture.packed_block(words, fixture.Q6K, 2, 0, 1, False)

        def probes(block):
            d, = struct.unpack_from("<e", block, 208)
            before_scale, = struct.unpack_from("<b", block, 205)
            scale, = struct.unpack_from("<b", block, 206)
            # Literal lanes 208 and 224 in the second 128-value region.
            before_code = (block[80] >> 4) + 16 * ((block[176] >> 4) & 3)
            code = (block[96] >> 4) + 16 * (block[160] >> 6)
            return d * before_scale * (before_code - 32), d * scale * (code - 32)

        self.assertEqual(probes(packed), (-1079.0, -1079.0))
        self.assertEqual(probes(flipped(packed, 160, 0x80)), (-1079.0, 1577.0))
        self.assertEqual(probes(flipped(packed, 206, 0x80)), (-1079.0, 585.0))

    def test_library_is_verified_before_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory).resolve() / "ggml.dylib"
            library.write_bytes(b"synthetic library placeholder")
            with patch.object(fixture, "GGML", library), patch.object(fixture.ctypes, "CDLL") as load:
                with self.assertRaisesRegex(ValueError, "digest"):
                    fixture.load_decoders()
                load.assert_not_called()
                digest = hashlib.sha256(library.read_bytes()).hexdigest()
                with patch.object(fixture, "GGML_SHA256", digest):
                    fixture.load_decoders()
                load.assert_called_once_with(str(library))


if __name__ == "__main__":
    unittest.main()
