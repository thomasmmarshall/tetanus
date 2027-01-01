import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

import calibrate
import collect


class Collection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        contracts = {w: json.dumps(collect.contract(w)) for w in ("pp512", "tg128")}
        for index, key in enumerate(calibrate.schedule()):
            name, block, arm, request = key
            folder = cls.root / f"{name}-{block}-{arm}"
            folder.mkdir(exist_ok=True)
            if index == 0:
                cls.first = folder
            identity = dict(workload=name, request=int(request))
            timing = dict(**identity, status="ok", elapsed_ns=100, page_size=16384,
                          peak_rss_bytes=4000, phys_footprint_bytes=2000,
                          peak_phys_footprint_bytes=3000, swap_before_pages=int(index > 0),
                          swap_after_pages=1, outer_swap_page_size=16384,
                          outer_swap_before_pages=int(index > 0), outer_swap_after_pages=1)
            env = dict(**identity, before_ns=index * 200 + 1, after_ns=index * 200 + 150,
                       thermal_before="nominal", thermal_after="fair",
                       pressure_before="normal", pressure_after="elevated" if index == 2 else "normal",
                       interrupted=False, process_id=1 + index // 6)
            for file, row in (("requests.jsonl", timing), ("environment.jsonl", env)):
                with (folder / file).open("a") as stream:
                    print(json.dumps(row), file=stream)
            (folder / f"receipt-{request}.json").write_text(contracts[name])

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_complete(self):
        result = collect.collect(self.root)
        rows = list(csv.DictReader(io.StringIO(result)))
        self.assertEqual(len(rows), 240)
        self.assertEqual(rows[0]["swap_after"], "1")
        self.assertEqual(rows[2]["pressure"], "elevated")
        self.assertEqual(rows[-1]["workload"], "tg128")

    def test_startup_only_swap_blocks_readiness(self):
        path = self.first / "requests.jsonl"
        original = path.read_text()
        try:
            lines = original.splitlines()
            # Startup changed the system counter before native request telemetry.
            lines[0] = json.dumps({**json.loads(lines[0]), "swap_before_pages": 1})
            path.write_text("\n".join(lines))
            report = calibrate.analyze(io.StringIO(collect.collect(self.root)))["pp512"]
            self.assertEqual(report["flags"][0]["swap_pages"], 1)
            self.assertEqual(report["flags"][0]["request"], "0")
            self.assertEqual(len(report["flags"]), 2)
            self.assertFalse(report["ready"])
        finally:
            path.write_text(original)

    def test_reject(self):
        for file, index, field, value in [
            ("requests.jsonl", 0, "outer_swap_error", "sample failed"),
            ("requests.jsonl", 0, "outer_swap_page_size", 4096),
            ("requests.jsonl", 0, "outer_swap_before_pages", 1),
            ("requests.jsonl", 0, "outer_swap_after_pages", 0),
            ("requests.jsonl", 1, "swap_before_pages", 0),
            ("requests.jsonl", 1, "outer_swap_before_pages", 0),
            ("requests.jsonl", 0, "request", False),
            ("requests.jsonl", 1, "page_size", 4096),
            ("requests.jsonl", 2, "elapsed_ns", 200),
            ("requests.jsonl", 1, "peak_rss_bytes", 100),
            ("requests.jsonl", 1, "peak_phys_footprint_bytes", 2500),
            ("requests.jsonl", 0, "phys_footprint_bytes", 3001),
            ("requests.jsonl", 1, "status", "failed"),
            ("environment.jsonl", 1, "process_id", 9),
            ("environment.jsonl", 1, "before_ns", 1),
            ("environment.jsonl", 1, "thermal_before", "serious"),
            ("environment.jsonl", 1, "pressure_after", "critical"),
            ("environment.jsonl", 0, "interrupted", True),
            ("receipt-0.json", 0, "control", {}),
        ]:
            path = self.first / file
            original = path.read_text()
            rows = original.splitlines()
            rows[index] = json.dumps({**json.loads(rows[index]), field: value})
            try:
                path.write_text("\n".join(rows))
                with self.subTest(field=field), self.assertRaises(ValueError):
                    collect.collect(self.root)
            finally:
                path.write_text(original)

    def test_extra_arm(self):
        with tempfile.TemporaryDirectory(dir=self.root):
            with self.assertRaises(ValueError):
                collect.collect(self.root)

    def test_missing_or_duplicate(self):
        path = self.first / "requests.jsonl"
        original = path.read_text()
        try:
            for bad in ("", original.replace("{", '{"status":"failed",', 1)):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    collect.collect(self.root)
        finally:
            path.write_text(original)


if __name__ == "__main__":
    unittest.main()
