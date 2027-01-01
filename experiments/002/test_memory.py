"""No checkpoint, hardware sampler or native library is needed."""
import hashlib
import json
import multiprocessing
import socket
import time
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import memory as m
from sessions import Channel


def synthetic_capture(delta):
    import host_probe
    def capture(prefix, command, deadline):
        if command == host_probe.PRESSURE:
            return b"1\n"
        pages = 0 if "start" in prefix.name else delta
        return (f"Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
                f"Swapouts: {pages}.\n").encode()
    return capture


def fake_worker(pipe, *_):
    for name in m.diagnose.PHASES:
        pipe.send(("phase", name, 100))
        if pipe.recv() != ("continue", name):
            raise ValueError("unexpected ACK")
    pipe.close()


def capacity_worker(pipe, models, library, artifact, controls, context):
    if context != 768:
        raise ValueError("wrong context passed to memory worker")
    fake_worker(pipe)


def stalled(pipe):
    pipe.recv()


class Memory(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.host = Mock(swap_bytes=16384, flagged=True)
        self.process = Mock(pid=42, exitcode=0)
        self.process.is_alive.return_value = False
        self.pipe = Mock()
        self.pipe.recv.side_effect = [("phase", n, 100) for n in m.diagnose.PHASES]

    def execute(self):
        m.run_worker(self.process, self.pipe, Mock(), self.host, self.events.append,
                     time.monotonic() + 10)

    def spawn(self, target, fragment=None):
        left, right = socket.socketpair()
        if fragment:
            right.sendall(fragment)
        parent, child = m.ObservedChannel(left, self.host), Channel(right)
        process = multiprocessing.get_context("spawn").Process(target=target, args=(child,))
        m.run_worker(process, parent, child, self.host, self.events.append, time.monotonic() + 10)

    def test_last_aligned_capacity(self):
        path = m.Path(__file__).with_name("prompt-lengths.json")
        histogram = json.loads(path.read_bytes())
        canonical = json.dumps(histogram, sort_keys=True, separators=(",", ":")).encode()
        self.assertEqual(hashlib.sha256(canonical).hexdigest(),
                         "2181d0a0222c1ed496828cc4e5639020878ca00f21b8bbde8e40aa6d1d117278")
        maxima = []
        for arm, thought in (("instruct", 0), ("thinking-128", 128), ("thinking-512", 512)):
            costs = [int(length) + thought + int(thought > 0) + 16
                     for length, count in histogram[arm].items() for _ in range(count)]
            self.assertEqual(len(costs), 108)
            self.assertTrue(all(cost <= m.CONTEXT for cost in costs))
            maxima.append(max(costs))
        self.assertEqual(maxima, [217, 348, 732])
        self.assertEqual(m.CONTEXT, ((max(maxima) + 255) // 256) * 256)
        self.assertEqual(m.PROTOCOL, "instruct-memory768-v1")
        self.assertEqual(m.diagnose.DIAGNOSTIC_CONTEXT, 1024)

    def test_real_policy_synthetic_host(self):
        # No hardware probes. Trigger the rolling limit exactly at the first forced edge.
        with TemporaryDirectory() as tmp, patch("host_probe._capture", synthetic_capture(8192)):
            directory = m.Path(tmp) / "host"
            self.host = m.HostProbe(directory, m.Monitor("memory", time.monotonic_ns() + 10**10))
            with self.assertRaises(ValueError):
                self.execute()
            self.pipe.send.assert_not_called()
            self.assertTrue(self.host.flagged)
            self.assertEqual(self.host.swap_bytes, 128 << 20)
            self.assertTrue(list(directory.glob("*-finish.json")))
            self.assertEqual(self.events[-2]["event"], "terminal_after_stop")
            self.assertFalse(any(e["event"] == "cleanup_failed" for e in self.events))

    def test_new_terminal_error_with_same_reason_is_retained(self):
        self.host.error = self.host.terminal_error = "bad pair"
        self.host.sample.side_effect = ValueError("bad pair")
        self.host.finish.side_effect = ValueError("bad pair")
        with self.assertRaisesRegex(ValueError, "bad pair"):
            self.execute()
        self.assertEqual(self.events[-2]["event"], "cleanup_failed")
        self.assertEqual(self.events[-2]["stage"], "terminal")

    def test_memory_class_retains_flagged_swap(self):
        with TemporaryDirectory() as tmp, patch("host_probe._capture", synthetic_capture(4096)), \
                patch.object(m.diagnose, "probe", capacity_worker):
            m.measure(None, m.Path(tmp) / "synthetic", None, {}, self.events.append)
        self.assertEqual(self.events[-1], dict(event="memory", swap_bytes=64 << 20, flagged=True))

    def test_real_transport_and_exit(self):
        self.spawn(fake_worker)
        self.assertEqual(self.host.sample.call_count, 8)
        self.assertEqual(self.events[-2:], [dict(event="joined", exitcode=0),
                                           dict(event="memory", swap_bytes=16384, flagged=True)])
        self.host.finish.assert_called_once()

    def test_stalled_frames_poll_and_reap(self):
        for fragment in (b"\x00", b"\x00\x00\x00\x09X"):
            with self.subTest(fragment=fragment):
                self.host.reset_mock()
                self.host.poll.side_effect = [None, None, ValueError("stale")]
                with self.assertRaisesRegex(ValueError, "stale"):
                    self.spawn(stalled, fragment)
                self.assertLess(self.events[-2]["exitcode"], 0)
                self.host.finish.assert_called_once()

    def test_stop_before_every_ack(self):
        for i in range(8):
            with self.subTest(index=i):
                self.pipe.reset_mock()
                self.pipe.recv.side_effect = [("phase", n, 100) for n in m.diagnose.PHASES]
                self.host.sample.side_effect = [None] * i + [ValueError("critical")]
                with self.assertRaisesRegex(ValueError, "critical"):
                    self.execute()
                self.assertEqual(self.pipe.send.call_count, i)

    def test_start_stop_and_terminal_failure(self):
        self.host.start.side_effect = ValueError("baseline")
        self.process.pid = None
        self.host.finish.side_effect = OSError("terminal")
        with self.assertRaisesRegex(ValueError, "baseline"):
            self.execute()
        self.process.start.assert_not_called()
        self.assertEqual(self.events[-2]["stage"], "terminal")
        self.assertEqual(self.events[-1]["reason"], "baseline")

    def test_terminal_failure_blocks_completion(self):
        self.host.finish.side_effect = ValueError("over limit")
        with self.assertRaisesRegex(ValueError, "over limit"):
            self.execute()
        self.assertEqual(self.events[-1]["stage"], "terminal")

    def test_cancel_and_unconfirmed_join(self):
        self.process.exitcode = None
        self.process.is_alive.return_value = True
        self.host.poll.side_effect = InterruptedError("cancelled")
        with self.assertRaisesRegex(InterruptedError, "cancelled"):
            self.execute()
        self.process.kill.assert_called_once()
        self.process.join.assert_called_once_with(2)
        self.host.finish.assert_called_once()
        self.assertEqual(self.events[-2]["stage"], "worker")

    def test_bad_phase_and_nonzero_exit(self):
        self.pipe.recv.side_effect = [("phase", "loaded", 1)]
        with self.assertRaisesRegex(ValueError, "milestone"):
            self.execute()
        self.pipe.send.assert_not_called()
        self.pipe.recv.side_effect = [("phase", n, 100) for n in m.diagnose.PHASES]
        self.process.exitcode = 1
        with self.assertRaisesRegex(RuntimeError, "worker failed"):
            self.execute()


if __name__ == "__main__":
    unittest.main()
