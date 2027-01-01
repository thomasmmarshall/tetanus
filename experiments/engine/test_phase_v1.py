import json
import unittest

from phase_v1 import validate, validate_rollout


def receipt(pool=False):
    header = {
        "schema": "phase-v1", "commit": "0a" * 20, "pid": 42,
        "registry_id": 1024, "page_bytes": 16384, "pool": pool,
        "schedules": [[3], [1, 1, 1], [1, 2], [2, 1]],
    }
    phases = [("baseline", None, None), ("verified_source", None, None)]
    for schedule, ends in enumerate(((3,), (1, 2, 3), (1, 3), (2, 3))):
        phases.append(("uploaded", schedule, None))
        phases.extend(("completed", schedule, end) for end in ends)
        phases.append(("released", schedule, None))
        if pool:
            phases.append(("drained", schedule, None))
        phases.append(("serialized", schedule, None))
    phases.append(("final", None, None))
    rows = [
        {
            "seq": seq, "begin_ns": seq * 5, "end_ns": seq * 5 + 5,
            "phase": phase, "schedule": schedule, "chunk_end": chunk_end,
            "phys_footprint_bytes": 1024 * seq,
            "lifetime_max_phys_footprint_bytes": 2048 * seq,
            "pressure_level": 1, "swapouts_pages": 7,
            "metal_current_allocated_bytes": 4096 * seq,
        }
        for seq, (phase, schedule, chunk_end) in enumerate(phases)
    ]
    return header, rows


def encode(header, rows):
    return b"".join(json.dumps(record).encode("utf-8") + b"\n" for record in (header, *rows))


def rollout():
    header, original = receipt()
    header.update(schema="phase-rollout-v1", schedules=[[1, 1, 1]])
    rows = [original[i] for i in (0, 1, 6, 7, 8, 9, 10, 11, 22)]
    for i, row in enumerate(rows):
        row.update(seq=i, schedule=0 if 2 <= i <= 7 else None)
    return header, rows


class RolloutTests(unittest.TestCase):
    def test_fixed_input_and_rollout_are_not_interchangeable(self):
        header, rows = rollout()
        raw = encode(header, rows)
        self.assertEqual(validate_rollout(raw), (header, rows))
        with self.assertRaises(ValueError):
            validate(raw)
        fixed, original = receipt()
        for h, r in (
            (fixed, original), (fixed, rows), (header, original),
            (dict(header, pool=True), rows), (dict(header, schedules=[[3]]), rows),
            (dict(header, schema="phase-v1"), rows), (header, rows[:4] + rows[5:]),
        ):
            with self.assertRaises(ValueError):
                validate_rollout(encode(h, r))
        for key, value in (("chunk_end", 1), ("schedule", 1), ("phase", "drained")):
            changed = rows.copy()
            changed[4] = dict(changed[4], **{key: value})
            with self.assertRaises(ValueError):
                validate_rollout(encode(header, changed))


class PhaseV1Tests(unittest.TestCase):
    def test_both_pool_modes_round_trip(self):
        for pool, count in ((False, 23), (True, 27)):
            with self.subTest(pool=pool):
                header, rows = receipt(pool)
                self.assertEqual(len(rows), count)
                self.assertEqual(validate(encode(header, rows)), (header, rows))

    def test_telemetry_is_structural_only(self):
        header, rows = receipt()
        rows[-2].update(pressure_level=2, swapouts_pages=8)
        rows[-1].update(
            pressure_level=4, swapouts_pages=9, begin_ns=rows[-1]["end_ns"],
        )
        self.assertEqual(validate(encode(header, rows)), (header, rows))

    def test_invalid_framing_and_json(self):
        raw = encode(*receipt())
        variants = (
            b"", b"\n", raw[:-1], raw.replace(b"\n", b"\r\n"), raw + b"\n",
            b"\xef\xbb\xbf" + raw, b"\xff" + raw,
            raw.replace(b'{"schema"', b'{"schema": "phase-v1", "schema"', 1),
            raw.replace(b'{"seq"', b'{"seq": 0, "seq"', 1),
            raw.replace(b'"pid": 42', b'"pid": NaN', 1),
            raw.replace(b'"pid": 42', b'"pid": Infinity', 1),
            raw.replace(b'"pid": 42', b'"pid": -Infinity', 1),
            raw.replace(b'"seq": 0', b'"seq": -0', 1),
            raw.replace(b'"pid": 42', b'"pid": ' + b"[" * 10000 + b"0" + b"]" * 10000, 1),
        )
        for index, value in enumerate(variants):
            with self.subTest(index=index), self.assertRaises(ValueError):
                validate(value)

    def test_invalid_header(self):
        for key, value in (
            ("schema", "phase-v2"), ("commit", "A" * 40), ("commit", "a" * 39),
            ("commit", 42), ("pid", True), ("pid", 0), ("registry_id", -1),
            ("registry_id", 0), ("page_bytes", 1.0), ("page_bytes", 0),
            ("registry_id", 1 << 64),
            ("pool", 0), ("extra", 0), ("schedules", [[3]]),
            ("schedules", [[3], [True, 1, 1], [1, 2], [2, 1]]),
            ("schedules", [[3.0], [1, 1, 1], [1, 2], [2, 1]]),
        ):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                header, rows = receipt()
                header[key] = value
                validate(encode(header, rows))

    def test_invalid_phase_or_telemetry(self):
        for index, key, value in (
            (0, "phase", "verified_source"), (0, "schedule", 0),
            (0, "chunk_end", 0), (0, "seq", False), (0, "end_ns", -1),
            (0, "pressure_level", 3), (0, "phys_footprint_bytes", 1.0),
            (0, "lifetime_max_phys_footprint_bytes", None),
            (0, "swapouts_pages", True), (0, "metal_current_allocated_bytes", -1),
            (0, "end_ns", 1 << 64), (1, "swapouts_pages", 6),
            (1, "phys_footprint_bytes", 2049), (2, "lifetime_max_phys_footprint_bytes", 2047),
            (0, "extra", 1), (1, "seq", 0), (1, "begin_ns", 4),
            (1, "begin_ns", 11), (2, "schedule", False), (2, "schedule", None),
            (3, "chunk_end", 2), (3, "chunk_end", 3.0),
            (4, "phase", "drained"), (7, "chunk_end", True),
            (-1, "phase", "serialized"),
        ):
            with self.subTest(index=index, key=key, value=value), self.assertRaises(ValueError):
                header, rows = receipt()
                rows[index][key] = value
                validate(encode(header, rows))

    def test_missing_and_duplicate_phases(self):
        header, rows = receipt(pool=True)
        for variant in (rows[:-1], rows + rows[-1:], rows[:5] + rows[6:]):
            with self.subTest(count=len(variant)), self.assertRaises(ValueError):
                validate(encode(header, variant))

    def test_u64_max_is_representable(self):
        header, rows = receipt()
        header["registry_id"] = (1 << 64) - 1
        rows[-1]["swapouts_pages"] = (1 << 64) - 1
        self.assertEqual(validate(encode(header, rows)), (header, rows))

    def test_missing_fields(self):
        header, rows = receipt()
        del header["pool"]
        with self.assertRaises(ValueError):
            validate(encode(header, rows))
        header, rows = receipt()
        del rows[0]["metal_current_allocated_bytes"]
        with self.assertRaises(ValueError):
            validate(encode(header, rows))


if __name__ == "__main__":
    unittest.main()
