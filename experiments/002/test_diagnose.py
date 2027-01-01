"""Scripted allocation barriers only. Do not load a native model."""
from contextlib import contextmanager
import time
import unittest
from unittest.mock import Mock, patch

import diagnose as d


class Diagnostic(unittest.TestCase):
    def scenario(self, samples, messages=None):
        self.session = Mock()
        self.session.receive.side_effect = messages or [(name, 42) for name in d.PHASES]
        self.session.process.exitcode = 0
        self.events = []
        monitor = d.Monitor(Mock(side_effect=samples), self.events.append)
        monitor.read("allocation", "before")
        d.supervise(self.session, monitor, self.events.append, time.monotonic() + 5)

    def test_pressure_or_swap_blocks_next_stage(self):
        for i in range(len(d.PHASES)):
            for bad in [(16384, 4, 2), (16384, 5, 1), OSError()]:
                with self.assertRaises((RuntimeError, OSError)):
                    self.scenario([(16384, 4, 1)] * (i + 1) + [bad])
                self.assertEqual(self.session.pipe.send.call_count, i)
                self.assertEqual(self.events[-1]["edge"], d.PHASES[i])

    def test_order_and_exit(self):
        self.scenario([(16384, 4, 1)] * 8)
        self.assertEqual([x.args[0] for x in self.session.pipe.send.call_args_list],
                         [("continue", name) for name in d.PHASES])
        self.session.process.join.assert_called_once()
        for bad in [("loaded", 1), ("spawn", 0), EOFError()]:
            with self.assertRaises((ValueError, EOFError)):
                self.scenario([(16384, 4, 1)], [bad])
            self.session.pipe.send.assert_not_called()

    def test_real_barrier_order_without_decode(self):
        trace = []

        @contextmanager
        def scoped(name, instance):
            trace.append("enter " + name)
            yield instance
            trace.append("exit " + name)

        channel = Mock()
        channel.send.side_effect = lambda message: trace.append(message[1])
        channel.recv.side_effect = [("continue", step) for step in d.PHASES]
        model = Mock(spec=["open_context", "effective_settings"])
        model.open_context.return_value = scoped("context", object())
        with (patch.object(d, "verify_checkpoint", return_value=scoped("file", Mock(artifact_id="a"))),
              patch.object(d, "open_model", return_value=scoped("model", model)),
              patch.object(d, "validate_runtime") as validate):
            d.probe(channel, None, None, "a", d.read_registration()["settings"])
        validate.assert_called_once()
        self.assertEqual(trace, ["spawn", "enter file", "verified", "enter model", "loaded",
                                 "enter context", "allocated", "exit context", "freed",
                                 "exit model", "unloaded", "exit file", "closed"])

    def test_wrong_ack_cannot_start_verification(self):
        channel = Mock()
        channel.recv.return_value = ("continue", "verified")
        with patch.object(d, "verify_checkpoint") as check, self.assertRaises(ValueError):
            d.probe(channel, None, None, None, {})
        check.assert_not_called()
        channel.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
