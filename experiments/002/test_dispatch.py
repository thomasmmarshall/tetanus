"""Only fake worker responses and synthetic telemetry. No model access."""
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import socket
from live import native
import unittest
from unittest.mock import Mock, patch
from preflight.check import PreparedRequest

from harness import matched
import launch
import plan
import sessions
import supervisor


def echo(channel):
    try:
        channel.send(channel.recv())
    finally:
        channel.close()


class Fake:
    def __init__(self):
        self.opened = []
        self.requests = []
        self.fail_at = None

    @contextmanager
    def start(self, root, lib, arm, settings, preflight, deadline, emit):
        if self.fail_at == len(self.opened):
            raise RuntimeError("injected startup failure")
        self.opened.append(arm.checkpoint)
        self.phase = preflight
        yield self

    def cell(self, request, expected, deadline):
        self.requests.append(request)
        arm = request.arm
        proof = dict(sha256=plan.digest(request.prompt.encode()), prompt_tokens=30, end=151645,
                     final_lengths={k: 2 for k in request.choices},
                     thought_end=151668 if arm.thinks else None, closure=[151668] if arm.thinks else [],
                     required=30 + arm.reasoning_limit + int(arm.thinks) + request.final_limit)
        runtime = dict(backend=sessions.LLAMA_BUILD.decode("ascii"), llama_version="1.2.0",
                       ggml_version="1.4.0", device="MTL0", requested_gpu_layers=-1,
                       kv_type="f16", flash_attention="disabled", context_limit=2048,
                       allocated_context_capacity=2048, batch=512, microbatch=512, threads=4,
                       batch_threads=4, sequences=1, sampling="greedy-lowest-token-id-on-tie")
        receipt = None
        if not self.phase:
            reason = matched.ReasoningStop.CAPPED if arm.thinks else matched.ReasoningStop.DISABLED
            receipt = matched.Receipt(30, arm.reasoning_limit, int(arm.thinks), 2, 90, reason,
                                      matched.FinalStop.COMPLETE, request.choices[0])
        return proof, receipt, runtime


class Dispatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = plan.assemble(plan.read_registration(), plan.export())

    def setUp(self):
        self.fake = Fake()
        self.events = []

    def execute(self, approved=None, sample=lambda: (16384, 7, 1)):
        return supervisor.execute(self.plan, None, None, self.events.append, approved=approved,
                                  start=self.fake.start, sample=sample)

    def test_order_and_coverage(self):
        proofs = self.execute()
        self.assertEqual(len(proofs), 324)
        self.assertEqual(len(self.fake.opened), 2)
        self.assertEqual(self.events[-1]["coverage"]["instruct"]["prepared"], 108)
        self.setUp()
        rows = self.execute(proofs)
        self.assertEqual(len(self.fake.opened), 18)
        self.assertEqual(len(set((r.case_id, r.arm_id) for r in rows)), 324)
        self.assertEqual(sum(ev["event"] == "window" for ev in self.events), 343)
        for i, row in enumerate(rows):
            block, sweep = divmod(i // 18, 3)
            index = block + 6 * (i % 18)
            self.assertEqual(row.seed, 20270101 + index)
            self.assertEqual(row.case_id, self.plan.cases[index].id)
            self.assertEqual(row.arm_id, self.plan.config["schedule"]["arm_orders"][block][sweep])
            self.assertFalse(hasattr(self.fake.requests[i], "expected"))
        from outcomes import report
        result = report(self.plan.cases, rows, self.plan.exports)
        self.assertEqual(result["arms"]["thinking-512"]["total"]["episodes"], 108)
        plan.canonical(result)

    def test_truncated_final_is_an_attempted_miss(self):
        proofs = self.execute()
        self.setUp()
        normal = self.fake.cell

        def truncated(*args):
            proof, receipt, runtime = normal(*args)
            return proof, replace(receipt, final_tokens=16, answer=None,
                                  final_stop=matched.FinalStop.FINAL_LIMIT), runtime

        self.fake.cell = truncated
        rows = self.execute(proofs)
        self.assertFalse(any(row.correct for row in rows))
        for counts in self.events[-1]["coverage"].values():
            self.assertEqual(counts["invalid_or_truncated"], 108)
            self.assertEqual(counts["incorrect"], 108)

    def test_private_outputs_across_both_phases(self):
        sha = "a" * 40
        args = Mock(phase="preflight", released_commit=sha, models=None)

        def simulate(plan, models, library, emit, approved):
            return supervisor.execute(plan, models, library, emit, approved=approved,
                                      start=self.fake.start, sample=lambda: (16384, 7, 1))

        def compile_fake(path):
            path.write_bytes(b"fake")
            return path

        with (TemporaryDirectory() as tmp,
              patch.object(launch, "command", side_effect=[sha, "", sha, ""]),
              patch.object(launch.Path, "cwd", return_value=plan.ROOT.parents[1]),
              patch.object(launch, "export", return_value=self.plan.exports),
              patch.object(launch, "metadata", return_value={"sha": sha}),
              patch.object(launch, "compile_shim", side_effect=compile_fake),
              patch.object(launch, "execute", side_effect=simulate)):
            pre = Path(tmp) / ("002-preflight-" + sha)
            pre.mkdir()
            launch.run(args, pre)
            args.phase = "run"
            args.preflight_sha256 = plan.digest((pre / "approval.json").read_bytes())
            run = Path(tmp) / ("002-run-" + sha)
            run.mkdir()
            launch.run(args, run)
            self.assertFalse((pre / "outcomes.json").exists())
            self.assertTrue((run / "outcomes.json").is_file())
            events = [plan.json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
            self.assertTrue(events[-1]["completed"])
            self.assertEqual(sum(e["event"] == "attempt" for e in events), 324)

    def test_preflight_integrity(self):
        proofs = self.execute()
        provenance = {"commit": "a" * 40}
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            lib = directory / "shim.dylib"
            lib.write_bytes(b"placeholder")
            path = directory / "approval.json"
            path.write_text(plan.canonical(dict(provenance=provenance,
                                                 library=plan.digest(lib.read_bytes()), proofs=proofs)))
            expected = plan.digest(path.read_bytes())
            self.assertEqual(launch.load_approval(directory, expected, provenance, self.plan), (lib, proofs))
            lib.write_bytes(b"drift")
            with self.assertRaises(ValueError):
                launch.load_approval(directory, expected, provenance, self.plan)
            with self.assertRaises(ValueError):
                launch.load_approval(directory, "0" * 64, provenance, self.plan)
        proofs.popitem()
        with self.assertRaisesRegex(ValueError, "preflight cells"):
            self.execute(proofs)

    def test_registered_roster_and_controls(self):
        config = plan.read_registration()
        for name in self.plan.exports:
            data = dict(self.plan.exports)
            data[name] += b" "
            with self.assertRaisesRegex(ValueError, "export drift"):
                plan.assemble(config, data)
        config["settings"]["seed"] += 1
        with patch.object(plan.json, "loads", return_value=config), self.assertRaises(ValueError):
            plan.read_registration()

    def test_before_first_and_between_sweeps(self):
        proofs = self.execute()
        for loads in (0, 1):
            self.setUp()
            self.fake.fail_at = loads
            with self.assertRaisesRegex(RuntimeError, "startup failure"):
                self.execute(proofs)
            ledger = self.events[-1]
            self.assertFalse(ledger["completed"])
            self.assertEqual(list(ledger["states"].values()).count("unexecuted"), 324 - 18 * loads)
            self.assertNotIn("fatal_attempt", ledger["states"].values())

    def test_backend_timeout_and_receipt_fault(self):
        proofs = self.execute()
        for fault in ("timeout", "count", "prompt", "device", "label_length"):
            self.setUp()
            normal = self.fake.cell

            def broken(*args):
                if fault == "timeout":
                    raise TimeoutError
                proof, receipt, runtime = normal(*args)
                if fault == "count":
                    receipt = replace(receipt, final_tokens=17)
                elif fault == "label_length":
                    receipt = replace(receipt, final_tokens=3)
                elif fault == "prompt":
                    proof["sha256"] = "0" * 64
                else:
                    runtime["device"] = "CPU"
                return proof, receipt, runtime

            self.fake.cell = broken
            with self.assertRaises((TimeoutError, ValueError)):
                self.execute(proofs)
            states = list(self.events[-1]["states"].values())
            self.assertEqual(states.count("fatal_attempt"), 1)
            self.assertEqual(states.count("unexecuted"), 323)
            self.assertEqual(sum(e["event"] == "window" for e in self.events), 3)

    def test_host_sample_requires_unambiguous_counters(self):
        header = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        counter = "Swapouts:     700.\n"
        with patch.object(supervisor.subprocess, "check_output", side_effect=[header + counter, "1"]):
            self.assertEqual(supervisor.host_sample(), (16384, 700, 1))
        for output in (header, counter, header + counter * 2, "page size of 1 bytes\n" + counter):
            with patch.object(supervisor.subprocess, "check_output", return_value=output):
                with self.assertRaises(ValueError):
                    supervisor.host_sample()

    def test_stop_on_host_drift(self):
        normal = (16384, 7, 1)
        for bad in ((16384, 8, 1), (16384, 6, 1), (4096, 7, 1), (16384, 7, 2), OSError()):
            self.setUp()
            sample = Mock(side_effect=[normal, normal, normal, bad, normal, normal])
            with self.assertRaises((RuntimeError, OSError)):
                self.execute(sample=sample)
            self.assertEqual(len(self.fake.requests), 1)
            self.assertFalse(self.events[-1]["completed"])
            self.assertEqual(list(self.events[-1]["states"].values()).count("fatal_attempt"), 1)
            self.assertFalse(any(e["event"] == "verified" for e in self.events))
            if bad == (16384, 8, 1):
                self.assertTrue(any(event.get("increased") for event in self.events))

    def test_preflight_and_drift_never_decode(self):
        arm = self.plan.arms[0]
        request = self.plan.request(arm, 0)
        prepared = PreparedRequest((42,), None, (), 151645, {"YES": (1,)}, 17)
        verified = Mock(artifact_id=arm.artifact_id)
        session = Mock()
        _, _, session.effective_settings = self._fake_preparation(request)
        runtime = sessions.RuntimeSettings()
        for phase in (True, False):
            pipe = Mock()
            pipe.recv.side_effect = [(request, None if phase else {"sha256": "bad"}), None]
            with (patch.object(sessions, "verify_checkpoint", return_value=nullcontext(verified)),
                  patch.object(sessions, "open_model", return_value=nullcontext(session)),
                  patch.object(sessions, "prepare_request", return_value=prepared),
                  patch.object(sessions, "validate_prepared") as validate,
                  patch.object(sessions, "LiveAdapter") as adapter):
                args = pipe, None, None, arm.checkpoint, runtime, phase
                if phase:
                    sessions.worker(*args)
                    validate.assert_called_once_with(request, prepared, session)
                    session.validate_context_capacity.assert_called_once()
                    self.assertIsNone(pipe.send.call_args_list[1].args[0][2])
                else:
                    with self.assertRaisesRegex(ValueError, "token plan changed"):
                        sessions.worker(*args)
                adapter.assert_not_called()
                pipe.close.assert_called_once()

    def _fake_preparation(self, request):
        self.fake.phase = True
        return self.fake.cell(request, None, None)

    def test_timeout_stops_worker_before_return(self):
        process = Mock()
        with self.assertRaises(TimeoutError):
            sessions.Session(Mock(), process).cell(None, None, time.monotonic() - 1)
        process.kill.assert_called_once()
        process.join.assert_called_once()

    def test_partial_frame_cannot_outlive_deadline(self):
        local, peer = socket.socketpair()
        with local, peer:
            session = sessions.Session(sessions.Channel(local), None)
            peer.sendall(b"\x00\x00\x00\x08x")
            with self.assertRaises(TimeoutError):
                session.receive("cell", time.monotonic() + 0.05)

    def test_channel_round_trip(self):
        local, peer = socket.socketpair()
        with local, peer:
            a, b = sessions.Channel(local), sessions.Channel(peer)
            request = self.plan.request(self.plan.arms[0], 0)
            a.send(request, time.monotonic() + 5)
            self.assertEqual(b.recv(time.monotonic() + 5), request)
            peer.shutdown(socket.SHUT_WR)
            with self.assertRaises(EOFError):
                a.recv(time.monotonic() + 5)

    def test_spawn_channel(self):
        a, b = map(sessions.Channel, socket.socketpair())
        worker = sessions.multiprocessing.get_context("spawn").Process(target=echo, args=(b,))
        worker.start()
        b.close()
        try:
            deadline = time.monotonic() + 10
            request = self.plan.request(self.plan.arms[1], 10)
            a.send(request, deadline)
            self.assertEqual(a.recv(deadline), request)
            worker.join(5)
            self.assertEqual(worker.exitcode, 0)
        finally:
            a.close()
            if worker.is_alive():
                worker.kill()
            worker.join()
            worker.close()

    def test_first_context_requires_exact_capacity(self):
        session = object.__new__(native._Session)
        session.settings = native.RuntimeSettings()
        session.capacity = None
        session.context_live = False
        session.model = 1
        session.lib = Mock()
        session.lib.study_context_capacity.return_value = 2080
        with self.assertRaisesRegex(RuntimeError, "capacity drift"):
            with session.open_context(2048, 0):
                self.fail("unexpected decode access")
        session.lib.study_context_free.assert_called_once()
        session.lib.study_append.assert_not_called()

    def test_bad_generation_post_sample_excludes_receipt(self):
        proofs = self.execute()
        self.setUp()
        normal = (16384, 7, 1)
        sample = Mock(side_effect=[normal] * 3 + [(16384, 7, 2), normal, normal])
        with self.assertRaises(RuntimeError):
            self.execute(proofs, sample)
        counts = self.events[-1]["coverage"]["instruct"]
        self.assertEqual((counts["attempted"], counts["fatal_attempt"], counts["verified"],
                          counts["correct"], counts["incorrect"]), (1, 1, 0, 0, 0))

    def test_expired_worker_deadline(self):
        pipe = Mock()
        with self.assertRaises(TimeoutError):
            sessions.Session(pipe, None).receive("cell", time.monotonic() - 1)
        pipe.recv.assert_not_called()


    def test_post_load_pressure_stops_preflight_before_first_cell(self):
        self._assert_post_load_stop(0)

    def test_post_load_pressure_and_swap_stop_preflight_before_first_cell(self):
        self._assert_post_load_stop(1532)

    def _assert_post_load_stop(self, swap_delta):
        sha = "a" * 40
        args = Mock(phase="preflight", released_commit=sha, models=None)
        normal = (16384, 7, 1)
        elevated = (16384, 7 + swap_delta, 2)
        sample = Mock(side_effect=[normal, normal, elevated, elevated, elevated])

        def simulate(registered, models, library, emit, approved):
            return supervisor.execute(registered, models, library, emit, approved=approved,
                                      start=self.fake.start, sample=sample)

        def compile_fake(path):
            path.write_bytes(b"fake")
            return path

        with (TemporaryDirectory() as tmp,
              patch.object(launch, "command", side_effect=[sha, ""]),
              patch.object(launch.Path, "cwd", return_value=plan.ROOT.parents[1]),
              patch.object(launch, "export", return_value=self.plan.exports),
              patch.object(launch, "metadata", return_value={"sha": sha}),
              patch.object(launch, "compile_shim", side_effect=compile_fake),
              patch.object(launch, "execute", side_effect=simulate)):
            directory = Path(tmp) / ("002-preflight-" + sha)
            directory.mkdir()
            with self.assertRaisesRegex(RuntimeError, "host pressure or swap counter stop"):
                launch.run(args, directory)
            self.assertFalse((directory / "approval.json").exists())
            self.assertFalse((directory / "outcomes.json").exists())
            events = [plan.json.loads(line) for line in
                      (directory / "events.jsonl").read_text().splitlines()]

        self.assertEqual(self.fake.opened, [self.plan.arms[0].checkpoint])
        self.assertEqual(self.fake.requests, [])
        self.assertFalse(any(e["event"] in {"attempt", "verified"} for e in events))
        post_load, = (e for e in events if e["event"] == "sample"
                      and e["scope"] == "instruct/single-step-original")
        self.assertEqual((post_load["pressure"], post_load["delta"], post_load["increased"]),
                         (2, swap_delta, swap_delta > 0))
        self.assertEqual({e["scope"]: e["swap_pages"] for e in events if e["event"] == "window"},
                         {"sweep/0": swap_delta, "process": swap_delta})
        ledger, = (e for e in events if e["event"] == "ledger")
        self.assertFalse(ledger["completed"])
        self.assertEqual(len(ledger["states"]), 324)
        self.assertEqual(set(ledger["states"].values()), {"unexecuted"})
        for counts in ledger["coverage"].values():
            self.assertEqual((counts["planned"], counts["attempted"], counts["prepared"],
                              counts["unexecuted"]), (108, 0, 0, 108))


if __name__ == "__main__":
    unittest.main()
