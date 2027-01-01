"""Reconstruct and check the Rust experiment without sharing its implementation."""

import bisect
import csv
import io
import math
from pathlib import Path
import struct
import subprocess
import sys


def binary16(value):
    return struct.unpack("<e", struct.pack("<e", value))[0]


def fixture(family, rows, cols):
    state = 0x71C05E01
    result = []
    for _ in range(rows):
        row = []
        for col in range(cols):
            state = (1664525 * state + 1013904223) % 2**32
            value = ((state // 2**24) - 128) / 128
            if family == "outliers":
                value *= 8 if col % 64 == 0 else 1 / 8
            elif family == "ternary":
                value = math.copysign(0.5, value) if abs(value) > 0.5 else 0.0
            row.append(value)
        result.append(row)
    return result


def best_ternary_scale(weights):
    magnitudes = sorted(map(abs, weights))
    cumulative = [0.0]
    for weight in magnitudes:
        cumulative.append(cumulative[-1] + weight)
    total = cumulative[-1]
    candidates = {binary16((total - prefix) / (len(weights) - index))
                  for index, prefix in enumerate(cumulative[:-1])}
    candidates.add(0.0)

    def excess_loss(scale):
        zero_count = bisect.bisect_right(magnitudes, scale / 2)
        return ((len(weights) - zero_count) * scale**2
                - 2 * scale * (total - cumulative[zero_count]))

    return min(candidates, key=lambda scale: (excess_loss(scale), scale))


def representation(weights, arm):
    if arm == "ternary_mean":
        scale = binary16(sum(map(abs, weights)) / len(weights))
    elif arm == "ternary_fit":
        scale = best_ternary_scale(weights)
    else:
        scale = binary16(max(map(abs, weights)) / 7)
    bits = 4 if arm == "four_bit" else 2
    levels = range(8 if bits == 4 else 2)
    distances = []
    wanted_codes = []
    for weight in weights:
        magnitude = min(levels, key=lambda level: abs(abs(weight) - level * scale))
        sign = 2 ** (bits - 1) if magnitude and weight < 0 else 0
        wanted_codes.append(2 if bits == 2 and sign else sign + magnitude)
        distances.append((abs(weight) - magnitude * scale) ** 2)
    return scale, wanted_codes, math.fsum(distances)


def decode_level(code, bits):
    if bits == 2:
        if code == 3:
            raise ValueError("reserved T01 ternary code")
        return (0, 1, -1)[code]
    sign, magnitude = divmod(code, 8)
    if sign and not magnitude:
        raise ValueError("reserved four-bit negative zero")
    return -magnitude if sign else magnitude


def check_t01_fixture(binary):
    # Row with [0, +0.5, -0.5, -0.5], 60 zeroes and a second group's -0.25.
    # Each code block comes before its little-endian binary16 scale.
    expected = bytes.fromhex("a4" + "00" * 15 + "0038"
                             + "02" + "00" * 15 + "0034")
    actual = subprocess.check_output([binary, "--t01-fixture"], text=True)
    assert bytes.fromhex(actual) == expected
    assert [decode_level(code, 2) for code in (0, 1, 2)] == [0, 1, -1]
    try:
        decode_level(3, 2)
    except ValueError:
        pass
    else:
        raise AssertionError("decoder accepted reserved T01 code")


def check_row(record):
    rows, cols, width = (int(record[name]) for name in ("rows", "cols", "group"))
    weights = fixture(record["family"], rows, cols)
    arm = record["arm"]
    group_rows = [[row[offset:offset + width] for offset in range(0, cols, width)]
                  for row in weights]
    count = len(group_rows[0])
    base_arm = "ternary_fit" if arm == "mixed" else arm
    expected = [representation(group, base_arm) for row in group_rows for group in row]
    upgrades = set()
    if arm == "mixed":
        alternatives = [representation(group, "four_bit") for row in group_rows for group in row]
        savings = [base[2] - four[2] for base, four in zip(expected, alternatives)]
        ranked = sorted(range(len(savings)), key=lambda index: (-savings[index], index))
        upgrades = {index for index in ranked[:len(savings) // 4] if savings[index] > 0}
        for index in upgrades:
            expected[index] = alternatives[index]

    payload = bytes.fromhex(record["payload_hex"])
    offset = code_bytes = scale_bytes = bitmap_bytes = padding = 0
    errors = []
    for row_index, row in enumerate(group_rows):
        bitmap = 0
        if arm == "mixed":
            size = math.ceil(count / 8)
            bitmap = int.from_bytes(payload[offset:offset + size], "little")
            assert bitmap >> count == 0
            offset += size
            bitmap_bytes += size

        for group_index, group in enumerate(row):
            index = row_index * count + group_index
            upgraded = bool(bitmap & (1 << group_index))
            assert upgraded == (index in upgrades)
            bits = 4 if arm == "four_bit" or upgraded else 2
            size = width * bits // 8
            packed = int.from_bytes(payload[offset:offset + size], "little")
            scale, = struct.unpack_from("<e", payload, offset + size)
            wanted_scale, wanted_codes, _ = expected[index]
            assert math.isfinite(scale) and math.copysign(1, scale) > 0
            assert scale == wanted_scale, (scale, wanted_scale)
            for coordinate in range(width):
                code = packed % 2**bits
                packed //= 2**bits
                level = decode_level(code, bits)
                if coordinate >= len(group):
                    assert code == 0
                    padding += 1
                    continue
                assert code == wanted_codes[coordinate], (code, wanted_codes[coordinate])
                errors.append(abs(group[coordinate] - level * scale))
            offset += size + 2
            scale_bytes += 2
            code_bytes += size

    assert offset == len(payload)
    counters = dict(upgrades=len(upgrades), code_bytes=code_bytes, scale_bytes=scale_bytes,
                    bitmap_bytes=bitmap_bytes, padding_slots=padding, payload_bytes=offset)
    for name, wanted in counters.items():
        assert int(record[name]) == wanted, (name, record[name], wanted)
    energy = math.fsum(value**2 for row in weights for value in row)
    sse = math.fsum(error**2 for error in errors)
    metrics = dict(bits_per_weight=8 * offset / (rows * cols), sse=sse,
                   source_energy=energy, relative_l2=math.sqrt(sse / energy) if energy else 0,
                   max_abs=max(errors))
    for name, wanted in metrics.items():
        assert math.isclose(float(record[name]), wanted, rel_tol=0, abs_tol=1e-10), (
            name, record[name], wanted)
    return sse


def main():
    binary, = sys.argv[1:]
    check_t01_fixture(binary)
    raw = subprocess.check_output([binary, "--payloads"], text=True)
    lines = raw.splitlines()
    aggregate = "".join(line.rsplit(",", 1)[0] + "\n" for line in lines)
    assert aggregate == subprocess.check_output([binary], text=True)
    results = Path(__file__).with_name("results.csv")
    assert aggregate == results.read_text()
    groups = {}
    for record in csv.DictReader(io.StringIO(raw)):
        key = (record["family"], record["rows"], record["cols"], record["group"])
        arms = groups.setdefault(key, {})
        assert record["arm"] not in arms
        try:
            arms[record["arm"]] = check_row(record)
        except AssertionError as error:
            raise AssertionError((key, record["arm"], error.args)) from error
    expected_keys = {(family, "8", cols, width)
                     for family in ("bounded", "outliers", "ternary")
                     for cols in ("128", "129", "255")
                     for width in ("64", "128")}
    assert groups.keys() == expected_keys
    for key, arms in groups.items():
        assert arms.keys() == {"ternary_mean", "ternary_fit", "four_bit", "mixed"}
        assert arms["ternary_fit"] <= arms["ternary_mean"] + 1e-10, key
        assert arms["mixed"] <= arms["ternary_fit"] + 1e-10, key
    print("Independently verified 72 payloads and reconstruction records")


if __name__ == "__main__":
    main()
