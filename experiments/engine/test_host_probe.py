"""Synthetic commands and clock only. Never query the machine running tests."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import host_probe as hp
from swap_monitor import Monitor


def vm(count):
    return (f"Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
            f"Pageouts: 100.\nSwapouts: {count}.\n").encode()


class ProbeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name) / "one"
        self.monitor = Mock()
        self.monitor.observe.return_value = 0
        self.probe = hp.HostProbe(self.directory, self.monitor)
        self.now = 10
        self.delay = 1
        self.raw = vm(5)
        self.pressure = b"1\n"
        self.fault = None
        for p in (patch.object(hp.time, "monotonic_ns", side_effect=lambda: self.now),
                  patch.object(hp.subprocess, "run", side_effect=self.run_command)):
            p.start()
            self.addCleanup(p.stop)

    def run_command(self, command, stdout, stderr, check, timeout):
        self.assertTrue(check)
        self.now += self.delay
        if command == hp.VM:
            stdout.write(self.raw)
        else:
            self.assertEqual(command, hp.PRESSURE)
            stdout.write(self.pressure)
            stderr.write(b"local")
            if self.fault:
                raise self.fault

    def status(self):
        return json.loads((self.directory / "status.json").read_text())

    def test_cadence_and_forced_barrier_use_completion_times(self):
        self.probe.start()
        self.assertEqual(self.probe.page_bytes, 16384)
        self.now = hp.SECOND + 9
        self.probe.poll()
        self.monitor.observe.assert_called_once_with(12, 16384, 5, 1)
        self.now += 1
        self.probe.poll()
        self.monitor.check_time.assert_called_with(self.now - 2)
        self.monitor.observe.assert_called_with(self.now, 16384, 5, 1)
        self.raw = vm(6)
        self.monitor.observe.return_value = 16384
        self.probe.sample()
        self.assertTrue(self.probe.flagged)
        self.probe.finish()
        self.assertEqual(self.status()["samples"], 4)
        self.assertTrue(self.status()["terminal"])
        self.assertIsNone(self.status()["error"])
        with self.assertRaises(ValueError):
            self.probe.finish()
        with self.assertRaises(FileExistsError):
            hp.HostProbe(self.directory, Mock()).start()

    def test_stop_still_counts_terminal_increase_without_monitor_reentry(self):
        self.probe.start()
        self.raw = vm(8)
        self.monitor.observe.side_effect = ValueError("performance stop")
        with self.assertRaisesRegex(ValueError, "performance stop"):
            self.probe.sample()
        self.assertTrue(self.status()["flagged"])
        self.raw = vm(10)
        with self.assertRaisesRegex(ValueError, "performance stop"):
            self.probe.finish()
        self.assertEqual(self.monitor.observe.call_count, 2)
        self.assertEqual(self.status()["swap_bytes"], 5 * 16384)
        self.assertEqual((self.directory / "000003-finish-vm.stdout").read_bytes(), vm(10))

    def test_performance_monitor_latches_before_returning_swap_count(self):
        self.probe.monitor = Monitor("performance", 20 * hp.SECOND)
        self.probe.start()
        self.now += hp.SECOND
        self.raw = vm(6)
        with self.assertRaisesRegex(ValueError, "performance"):
            self.probe.poll()
        self.raw = vm(8)
        with self.assertRaisesRegex(ValueError, "performance"):
            self.probe.finish()
        self.assertEqual(self.status()["swap_bytes"], 49152)
        self.assertIsNone(self.status()["terminal_error"])

    def test_reset_does_not_erase_prior_flag(self):
        self.probe.start()
        self.raw = vm(7)
        self.monitor.observe.return_value = 32768
        self.probe.sample()
        self.raw = vm(1)
        self.monitor.observe.side_effect = ValueError("reset")
        with self.assertRaisesRegex(ValueError, "reset"):
            self.probe.finish()
        self.assertEqual(self.status()["swap_bytes"], 32768)
        self.assertTrue(self.status()["flagged"])

    def test_stale_poll_and_terminal_io_error(self):
        self.probe.start()
        self.monitor.check_time.side_effect = ValueError("stale")
        with self.assertRaisesRegex(ValueError, "stale"):
            self.probe.poll()
        self.fault = OSError("missing command")
        with self.assertRaises(OSError):
            self.probe.finish()
        self.assertEqual(self.status()["error"], "stale")
        self.assertEqual(self.status()["terminal_error"], "missing command")
        self.assertTrue(self.status()["terminal"])

    def test_shared_budget_and_late_command(self):
        self.delay = hp.SECOND
        with self.assertRaisesRegex(ValueError, "deadline"):
            self.probe.start()
        self.assertEqual([c.kwargs["timeout"] for c in hp.subprocess.run.call_args_list], [2, 1])
        self.monitor.observe.assert_not_called()

    def test_partial_timeout_and_terminal_sample(self):
        self.fault = subprocess.TimeoutExpired("sysctl", 1)
        with self.assertRaises(ValueError):
            self.probe.start()
        self.assertEqual((self.directory / "000001-start-pressure.stderr").read_bytes(), b"local")
        self.fault = None
        with self.assertRaises(ValueError):
            self.probe.finish()
        self.assertTrue(self.status()["terminal"])

    def test_cancelled_sample_latches_and_terminal_pair_runs(self):
        self.probe.start()
        self.fault = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.probe.sample()
        self.fault = None
        with self.assertRaisesRegex(ValueError, "KeyboardInterrupt"):
            self.probe.finish()
        self.assertEqual(self.status()["samples"], 3)

    def test_reject_ambiguous_or_malformed_reports(self):
        for raw in (vm(0) * 2, b"", vm(-1), vm(2**64)):
            with self.assertRaises(ValueError):
                hp._counter(raw)
        self.pressure = b"1\n2"
        with self.assertRaises(ValueError):
            self.probe.start()
        self.assertFalse(self.probe.flagged)
        self.monitor.observe.assert_not_called()


if __name__ == "__main__":
    unittest.main()
