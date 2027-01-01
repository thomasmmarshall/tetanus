import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from replay_host import main

S = 10**9
PAGE = 16384
PAGES_PER_MIB = 64


class ReplayTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.rows = []
        self.swap = 0

    def write(self, name, data):
        (self.path / name).write_text(data)

    def pair(self, edge, time, pages=0, pressure=1, *, size=PAGE, error=None, duration=5):
        label = f"{len(self.rows) + 1:06d}-{edge}"
        self.write(label + "-vm.stdout",
                   f"Mach Virtual Memory Statistics: (page size of {size} bytes)\nSwapouts: {2**60 + pages}.\n")
        self.write(label + "-pressure.stdout", f"{pressure}\n")
        self.write(label + "-vm.stderr", "")
        self.write(label + "-pressure.stderr", "")
        if size == PAGE:
            self.swap = max(self.swap, PAGE * pages)
        row = dict(edge=edge, started_ns=time, completed_ns=time + duration, page_bytes=size,
                   swapouts_pages=2**60 + pages, pressure_level=pressure, swap_bytes=self.swap,
                   flagged=self.swap > 0)
        if error:
            row["error"] = error
        self.rows.append(row)
        self.write(label + ".json", json.dumps(row))

    def status(self, *, first=None, final=None):
        self.write("status.json", json.dumps(dict(samples=len(self.rows),
                   terminal=self.rows[-1]["edge"] == "finish", error=first, terminal_error=final,
                   page_bytes=PAGE, swap_bytes=self.swap, flagged=self.swap > 0)))

    def run_replay(self, *, mode="memory", worker="completed", deadline=None, policy=None):
        args = [str(self.path), "--mode", mode, "--status", worker]
        if policy is not None:
            args += ["--policy", policy]
        if deadline is not None:
            args += ["--deadline-ns", str(deadline)]
        with contextlib.redirect_stdout(io.StringIO()) as stream:
            code = main(args)
        result = json.loads(stream.getvalue())
        self.assertEqual(code, 0 if result["classification"] == "valid" else 1)
        return result

    def test_valid_external_stop_and_unverified_deadline(self):
        self.pair("start", 0)
        self.pair("forced", S // 2)
        self.pair("poll", S + S // 2)
        self.pair("finish", 4 * S + S // 2, 3)
        self.status()
        valid = self.run_replay(mode="production")
        self.assertEqual(valid["classification"], "valid")
        self.assertEqual(valid["swap_bytes"], 3 * PAGE)
        self.assertTrue(valid["production_target_missed"])
        self.assertEqual(valid["deadline"], "unverified")
        self.assertEqual(self.run_replay(worker="stopped")["classification"], "stopped-or-incomplete")
        self.assertEqual(self.run_replay(deadline=4 * S + S // 2 + 5)["reason"], "unrecorded-observed-stop")

    def test_status_only_and_terminal_evidence(self):
        self.pair("start", 0)
        self.pair("finish", 5 * S, 3, pressure=4, size=4096)
        self.status(first="private status-only text")
        r = self.run_replay(worker="stopped")
        self.assertEqual(r["first_host_stop"]["rule"], "unverified-status-only-stop")
        self.assertTrue(r["terminal"]["critical_pressure"])
        self.assertTrue(r["terminal"]["page_size_changed"])
        self.assertFalse(r["terminal"]["error_recorded"])
        self.assertNotIn("private status-only text", json.dumps(r))

    def test_signed_reset_preserves_high_water_after_stop(self):
        self.pair("start", 0)
        self.pair("forced", S, 6, pressure=4, error="rejected")
        self.pair("finish", 2 * S, 3)
        self.status(first="rejected")
        r = self.run_replay(worker="stopped")
        self.assertEqual(r["first_host_stop"]["observed_rule"], "critical-pressure")
        self.assertTrue(r["terminal"]["counter_decreased"])
        self.assertEqual(r["swap_bytes"], 6 * PAGE)

    def test_raw_counter_and_status_tampering(self):
        self.pair("start", 0)
        self.pair("finish", S)
        self.status()
        self.write("000002-finish-pressure.stdout", "4\n")
        self.assertEqual(self.run_replay()["reason"], "pressure-stdout-mismatch")
        self.write("000002-finish-pressure.stdout", "1\n")
        path = self.path / "status.json"
        payload = json.loads(path.read_text())
        self.write(path.name, json.dumps(dict(payload, flagged=True)))
        self.assertEqual(self.run_replay()["reason"], "status-summary-mismatch")
        self.write(path.name, json.dumps(payload))
        self.write("000002-finish-vm.stdout",
                   f"Mach Virtual Memory Statistics: (page size of {PAGE} bytes)\nSwapouts: 15.\n")
        self.assertEqual(self.run_replay()["reason"], "counter-stdout-mismatch")

    def test_research_threshold_exact(self):
        self.pair("start", 0)
        self.pair("forced", S, 64 * PAGES_PER_MIB - 1)
        self.pair("forced", 2 * S, 64 * PAGES_PER_MIB, error="limit")
        self.pair("finish", 3 * S, 64 * PAGES_PER_MIB + 1)
        self.status(first="limit")
        r = self.run_replay(mode="research")
        self.assertEqual(r["first_host_stop"]["observed_rule"], "research-swap")
        self.assertEqual(r["terminal"]["swap_bytes"], 64 * 2**20 + PAGE)

    def test_hard_swap_window_anchor(self):
        self.pair("start", 0)
        for time, mib in [(1, 40), (3, 100), (4, 120), (7, 120), (10, 120), (13, 227)]:
            self.pair("forced", time * S, mib * PAGES_PER_MIB)
        self.pair("finish", 13 * S + 5, 228 * PAGES_PER_MIB, error="window")
        self.status(first="window", final="window")
        self.assertEqual(self.run_replay()["first_host_stop"]["observed_rule"], "window-swap")

    def test_warning_and_probe_deadline_boundaries(self):
        self.pair("start", 0)
        self.pair("forced", S, pressure=2)
        self.pair("forced", 4 * S - 1, pressure=2)
        self.pair("finish", 4 * S + 5, pressure=2, duration=0, error="warning")
        self.status(first="warning", final="warning")
        self.assertEqual(self.run_replay()["first_host_stop"]["observed_rule"], "sustained-warning")
        row = dict(self.rows[-1], completed_ns=self.rows[-1]["started_ns"] + 2 * S)
        self.write("000004-finish.json", json.dumps(row))
        self.assertEqual(self.run_replay()["reason"], "recorded-stop-contradiction")
        self.write("000004-finish.json", json.dumps(dict(row, error="host probe deadline reached")))
        self.status(first="host probe deadline reached", final="host probe deadline reached")
        self.assertEqual(self.run_replay()["first_host_stop"]["observed_rule"], "probe-deadline")

    def test_known_stop_reason_requires_matching_evidence(self):
        self.pair("start", 0)
        self.pair("finish", S, pressure=4, error="job deadline reached")
        self.status(first="job deadline reached", final="job deadline reached")
        unverified = self.run_replay(worker="stopped")
        self.assertEqual(unverified["first_host_stop"]["recorded_rule"], "job-deadline")
        self.assertEqual(unverified["first_host_stop"]["observed_rule"], "critical-pressure")
        self.assertTrue(unverified["first_host_stop"]["deadline_unverified"])
        checked = self.run_replay(worker="stopped", deadline=10 * S)
        self.assertEqual(checked["reason"], "recorded-stop-contradiction")

    def test_latched_terminal_probe_must_still_respect_pair_deadline(self):
        self.pair("start", 0)
        self.pair("forced", S, pressure=4, error="critical memory pressure")
        self.pair("finish", 2 * S, duration=2 * S)
        self.status(first="critical memory pressure")
        checked = self.run_replay(worker="stopped")
        self.assertEqual(checked["reason"], "unrecorded-probe-deadline")
        row = dict(self.rows[-1], error="synthetic unrelated error")
        self.write("000003-finish.json", json.dumps(row))
        self.status(first="critical memory pressure", final="synthetic unrelated error")
        self.assertEqual(self.run_replay(worker="stopped")["reason"], "recorded-stop-contradiction")
        row["error"] = "host probe deadline reached"
        self.write("000003-finish.json", json.dumps(row))
        self.status(first="critical memory pressure", final="host probe deadline reached")
        checked = self.run_replay(worker="stopped")
        self.assertEqual(checked["first_host_stop"]["recorded_rule"], "critical-pressure")
        self.assertEqual(checked["terminal"]["observed_rule"], "probe-deadline")

    def test_impossible_terminal_error_after_latch(self):
        self.pair("start", 0)
        self.pair("forced", S, pressure=4, error="critical memory pressure")
        self.pair("finish", 2 * S, error="host probe deadline reached")
        self.status(first="critical memory pressure", final="host probe deadline reached")
        self.assertEqual(self.run_replay(worker="stopped")["reason"], "recorded-stop-contradiction")
        terminal = dict(self.rows[-1], error="system page size changed")
        self.write("000003-finish.json", json.dumps(terminal))
        self.status(first="critical memory pressure", final="system page size changed")
        self.assertEqual(self.run_replay(worker="stopped")["reason"], "monitor-error-after-stop")

    def test_known_swap_stop_validates_exact_byte_count(self):
        self.pair("start", 0)
        self.pair("finish", S, 1, error="performance requires zero additional swap: 9 bytes")
        reason = self.rows[-1]["error"]
        self.status(first=reason, final=reason)
        self.assertEqual(self.run_replay(mode="performance")["reason"], "recorded-stop-byte-mismatch")
        reason = f"performance requires zero additional swap: {PAGE} bytes"
        self.write("000002-finish.json", json.dumps(dict(self.rows[-1], error=reason)))
        self.status(first=reason, final=reason)
        checked = self.run_replay(mode="performance")
        self.assertEqual(checked["first_host_stop"]["rule"], "performance-swap")

    def test_sampled_monitor_stop_requires_completed_pair(self):
        self.pair("start", 0)
        self.pair("finish", S, error="critical memory pressure")
        row = self.rows[-1].copy()
        row.pop("completed_ns")
        row.pop("pressure_level")
        self.write("000002-finish.json", json.dumps(row))
        self.status(first="critical memory pressure", final="critical memory pressure")
        self.assertEqual(self.run_replay()["reason"], "monitor-error-without-observation")

    def test_v2_performance_allows_flagged_swap_below_cap(self):
        self.pair("start", 0)
        self.pair("finish", S, 1024 * PAGES_PER_MIB - 1)
        self.status()
        v2 = self.run_replay(mode="performance", policy="v2")
        self.assertEqual(v2["classification"], "valid")
        self.assertEqual(v2["policy"], "v2")
        self.assertTrue(v2["performance_target_missed"])
        self.assertEqual(self.run_replay(mode="performance")["reason"], "unrecorded-observed-stop")
        self.assertEqual(self.run_replay(mode="research", policy="v2")["classification"], "valid")

    def test_v2_cap_equality_stop_has_exact_bytes_and_terminal_rate(self):
        cap_bytes = 1024 * 2**20
        cap_pages = 1024 * PAGES_PER_MIB
        self.pair("start", 0)
        self.pair("forced", S, cap_pages - 1)
        reason = f"v2 cumulative swap limit reached: {cap_bytes} bytes"
        self.pair("forced", 2 * S, cap_pages, error=reason)
        self.pair("finish", 2 * S + S // 2, cap_pages + 2)
        self.status(first=reason)
        for mode in ("memory", "research", "correctness", "production", "performance"):
            with self.subTest(mode=mode):
                result = self.run_replay(policy="v2", mode=mode, worker="stopped")
                self.assertEqual(result["first_host_stop"]["rule"], "v2-cumulative-swap")
                self.assertEqual(result["swap_rates"][-1], {
                    "from_sample": 3, "to_sample": 4, "swap_bytes": 2 * PAGE, "elapsed_ns": S // 2,
                })
        bad = f"v2 cumulative swap limit reached: {cap_bytes - PAGE} bytes"
        self.write("000003-forced.json", json.dumps(dict(self.rows[2], error=bad)))
        self.status(first=bad)
        self.assertEqual(self.run_replay(policy="v2")["reason"], "recorded-stop-byte-mismatch")

    def test_rates_exclude_terminal_discontinuity_or_missing_pair(self):
        self.pair("start", 0)
        self.pair("forced", S, 4, pressure=4, error="critical memory pressure")
        self.pair("finish", 2 * S, 2)
        self.status(first="critical memory pressure")
        checked = self.run_replay(policy="v2", worker="stopped")
        expected = [{"from_sample": 1, "to_sample": 2, "swap_bytes": 4 * PAGE, "elapsed_ns": S}]
        self.assertEqual(checked["swap_rates"], expected)
        row = self.rows[-1].copy()
        row.pop("completed_ns")
        row.pop("pressure_level")
        row["error"] = "probe command failed"
        self.write("000003-finish.json", json.dumps(row))
        self.status(first="critical memory pressure", final="probe command failed")
        self.assertEqual(self.run_replay(policy="v2", worker="stopped")["swap_rates"], expected)

    def test_early_poll_and_incomplete_success_claim(self):
        self.pair("start", 0)
        self.status()
        self.assertEqual(self.run_replay()["classification"], "stopped-or-incomplete")
        self.pair("poll", S - 1)
        self.status()
        self.assertEqual(self.run_replay()["reason"], "early-poll")


if __name__ == "__main__":
    unittest.main()
