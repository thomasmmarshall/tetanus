import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from phase_report import main, reduce_receipt
from test_phase_v1 import encode, receipt, rollout


def pins(header):
    return {key: header[key] for key in ("commit", "pid", "page_bytes", "pool", "registry_id")}


class PhaseReportTests(unittest.TestCase):
    def test_ordered_rows_signed_deltas_and_swap_reconciliation(self):
        for pool in (False, True):
            with self.subTest(pool=pool):
                header, rows = receipt(pool)
                released = next(row for row in rows if row["phase"] == "released")
                released.update(phys_footprint_bytes=1, metal_current_allocated_bytes=2)
                following = rows[released["seq"] + 1]
                following.update(begin_ns=following["begin_ns"] + 2)
                for row in rows:
                    row["swapouts_pages"] += row["seq"]
                report = reduce_receipt(encode(header, rows), **pins(header))
                self.assertEqual(report["header"], header)
                self.assertEqual(report["identity"]["registry_id"], "matched")
                actual = report["rows"]
                self.assertEqual([{key: item[key] for key in original}
                                  for item, original in zip(actual, rows)], rows)
                drop = actual[released["seq"]]
                self.assertEqual(drop["footprint_change_from_previous_bytes"], 1 - 3072)
                self.assertEqual(drop["footprint_change_from_uploaded_bytes"], 1 - 2048)
                self.assertEqual(drop["metal_change_from_previous_bytes"], 2 - 12288)
                self.assertEqual(drop["metal_change_from_uploaded_bytes"], 2 - 8192)
                self.assertTrue(drop["new_lifetime_high"])
                self.assertEqual(actual[following["seq"]]["inter_sample_gap_ns"], 2)
                self.assertIsNone(actual[0]["new_lifetime_high"])
                self.assertIsNone(actual[0]["swap_change_from_previous_bytes"])
                self.assertIsNone(actual[1]["metal_change_from_uploaded_bytes"])
                self.assertEqual(actual[2]["metal_change_from_uploaded_bytes"], 0)
                self.assertEqual(sum(row["phase"] == "drained" for row in actual), 4 if pool else 0)
                page = header["page_bytes"]
                extra = int(pool)
                self.assertEqual(report["swap_bytes"], {
                    "baseline_to_verified_source": page,
                    "by_schedule": [page * (width + extra) for width in (4, 6, 5, 5)],
                    "last_serialized_to_final": page,
                    "total": page * (22 + 4 * extra),
                })
                self.assertEqual(actual[-1]["swap_change_from_baseline_bytes"], page * (len(rows) - 1))

    def test_rollout_requires_explicit_cli_schema(self):
        header, rows = rollout()
        for row in rows:
            row["swapouts_pages"] += row["seq"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "phase.jsonl"
            path.write_bytes(encode(header, rows))
            args = [str(path), "--commit", header["commit"], "--pid", "42",
                    "--registry-id", "receipt-only", "--page-bytes", "16384",
                    "--pool", "false", "--status", "completed"]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(args), 1)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main(args + ["--schema", "phase-rollout-v1"]), 0)
            report = json.loads(out.getvalue())
            self.assertEqual(len(report["rows"]), 9)
            self.assertEqual(report["swap_bytes"], {
                "baseline_to_verified_source": 16384, "by_schedule": [6 * 16384],
                "last_serialized_to_final": 16384, "total": 8 * 16384,
            })

    def test_cli_returns_only_classification_on_failure(self):
        header, rows = receipt()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "phase.jsonl"
            def invoke(status="completed", pid="42", registry="receipt-only"):
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    rc = main([
                        str(path), "--commit", header["commit"], "--pid", pid,
                        "--registry-id", registry, "--page-bytes", "16384",
                        "--pool", "false", "--status", status,
                    ])
                return rc, json.loads(output.getvalue())

            self.assertEqual(invoke(status="stopped"), (1, {"classification": "stopped"}))
            path.write_bytes(encode(header, rows)[:-1])
            self.assertEqual(invoke(), (1, {"classification": "invalid-receipt"}))
            path.write_bytes(encode(header, rows))
            self.assertEqual(invoke(pid="99"), (1, {"classification": "identity-mismatch"}))
            self.assertEqual(invoke(registry="1025"), (1, {"classification": "identity-mismatch"}))
            rc, result = invoke()
            self.assertEqual(rc, 0)
            self.assertEqual(result["identity"]["registry_id"], "receipt-only")
            self.assertNotIn("registry_id", result["identity"]["matched_fields"])
            rows[-1]["pressure_level"] = 4
            path.write_bytes(encode(header, rows))
            self.assertEqual(invoke(), (1, {"classification": "completion-mismatch"}))


if __name__ == "__main__":
    unittest.main()
