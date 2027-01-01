"""Scripted allocation barriers only. Do not load a native model."""
from contextlib import contextmanager
import time
import unittest
from unittest.mock import Mock, patch

import diagnose as d
from live import native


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
        self.scenario([(16384, 4, 1)] * (len(d.PHASES) + 1))
        self.assertEqual([x.args[0] for x in self.session.pipe.send.call_args_list],
                         [("continue", name) for name in d.PHASES])
        self.session.process.join.assert_called_once()
        for bad in [("loaded", 1), ("spawn", 0), EOFError()]:
            with self.assertRaises((ValueError, EOFError)):
                self.scenario([(16384, 4, 1)], [bad])
            self.session.pipe.send.assert_not_called()

    def test_real_barrier_order_without_decode(self):
        for capacity in (1024, 768):
            with self.subTest(capacity=capacity):
                self.check_barriers(capacity)

    def check_barriers(self, capacity):
        trace = []

        @contextmanager
        def scoped(name, instance):
            trace.append("enter " + name)
            yield instance
            trace.append("exit " + name)

        def load(library, verified, runtime, *, after_backend):
            self.assertEqual((runtime.context_limit, runtime.batch, runtime.microbatch), (capacity, 512, 64))
            after_backend()
            return scoped("model", model)

        channel = Mock()
        channel.send.side_effect = lambda message: trace.append(message[1])
        channel.recv.side_effect = [("continue", step) for step in d.PHASES]
        model = Mock(spec=["open_context", "effective_settings"])
        model.open_context.return_value = scoped("context", object())
        with (patch.object(d, "verify_checkpoint", autospec=True, return_value=scoped("file", Mock(artifact_id="a"))) as verify,
              patch.object(d, "open_model", side_effect=load),
              patch.object(d, "validate_runtime") as validate):
            registered = d.read_registration()["settings"]
            d.probe(channel, None, None, "a", registered, capacity)
        self.assertEqual(registered["context_limit"], 2048)
        model.open_context.assert_called_once_with(capacity, registered["seed"])
        verify.assert_called_once_with(d.Checkpoint.INSTRUCT_2507, None, uncached=True)
        validate.assert_called_once_with(model.effective_settings, dict(registered, context_limit=capacity),
                                         diagnostic_microbatch=64)
        self.assertEqual(trace, ["spawn", "enter file", "verified", "backend", "enter model", "loaded",
                                 "enter context", "allocated", "exit context", "freed",
                                 "exit model", "unloaded", "exit file", "closed"])

    def test_backend_stop_precedes_native_load_and_releases_lock(self):
        lib = Mock()
        barrier = Mock(side_effect=RuntimeError("pressure"))
        with patch.object(native, "_bind", return_value=lib):
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "pressure"):
                    with native.open_model(None, None, None, after_backend=barrier):
                        self.fail("load was not stopped")
        self.assertEqual(lib.study_backend_init.call_count, 2)
        self.assertEqual(lib.study_backend_free.call_count, 2)
        lib.study_model_open.assert_not_called()

    def test_diagnostic_microbatch_cannot_pass_matched_runtime(self):
        settings = d.read_registration()["settings"]
        model = object.__new__(native._Session)
        model.lib = Mock()
        model.model = 1
        model.context_live = False
        model.capacity = None
        model.settings = native.RuntimeSettings(microbatch=64)
        model.lib.study_context_capacity.return_value = 2048
        with model.open_context(2048, 0):
            model.lib.study_context_open_batched.assert_called_once_with(1, 2048, 512, 64, 4, True)
            d.validate_runtime(model.effective_settings, settings, diagnostic_microbatch=64)
            with self.assertRaises(ValueError):
                d.validate_runtime(model.effective_settings, settings)
        for value in (0, True, 513):
            with self.assertRaises(ValueError):
                native.RuntimeSettings(microbatch=value)

    def test_wrong_ack_cannot_start_verification(self):
        channel = Mock()
        channel.recv.return_value = ("continue", "verified")
        with patch.object(d, "verify_checkpoint") as check, self.assertRaises(ValueError):
            d.probe(channel, None, None, None, {})
        check.assert_not_called()
        channel.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
