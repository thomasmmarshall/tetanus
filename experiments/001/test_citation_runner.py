"""Exercise the complete registered matrix with an in-memory scripted backend."""
from contextlib import contextmanager
from functools import partial
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import citation_runner as runner
from citation_runner import citation, pilot, telemetry


class Runner(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.metadata = dict(runner_commit="1" * 40, hardware="fake", os_version="fake",
                             python_version="fake", backend_version="fake",
                             build_flags="fake")

    def test_registered_suffixes(self):
        for job in citation.schedule():
            case = citation.evaluate("case", job.family, job.world, "inline", "checklist")
            expected = case + pilot.FORMAT + (citation.GUIDE if job.guide else "")
            if job.present and job.worksheet:
                unit, billed = map(int, re.search(r"at (\d+) pence per unit, totaling (\d+) pence", case).groups())
                units = int(re.search(r"confirms (\d+) units received", case)[1])
                expected += (f"\nArithmetic worksheet before policy is applied: confirmed units multiplied "
                             f"by the price per unit = {units * unit} pence. Billed total minus that product = "
                             f"{billed - units * unit} pence.")
            if not job.present:
                self.assertEqual(citation.compose(case, job.guide, True), expected)
            self.assertEqual(job.prompt, expected)

    def collect(self, generate):
        @contextmanager
        def fake_server(name, *, verified):
            self.assertEqual(name, "qwen3-4b")
            verified(telemetry.MODEL_ENTRY)
            yield pilot.Llama(1, "fake")

        def sample():
            return telemetry.SwapSample(100, 16384)

        with patch.object(pilot, "server", fake_server), patch.object(pilot.Llama, "generate", generate), \
                patch.object(telemetry, "process_swap", partial(telemetry.process_swap, sample=sample)), \
                patch.object(telemetry, "episode_swap", partial(telemetry.episode_swap, sample=sample)):
            runner.collect(self.directory, self.metadata)

    def read(self, name):
        return [json.loads(line) for line in (self.directory / name).read_text().splitlines()]

    def test_full_scripted_run(self):
        def generate(engine, messages, remaining):
            self.assertEqual(engine.grammar, runner.ANSWER_GRAMMAR)
            self.assertEqual((len(messages), remaining), (1, 256))
            return citation.scripted_reply(messages[0]["content"]), 100, "stop"

        self.collect(generate)
        events = self.read("events.jsonl")
        self.assertEqual([e["event"] for e in events], ["provenance", "manifest_verified"] + ["swap"] * 57)
        self.assertEqual(events[-1]["scope"], "process")
        rows = self.read("rows.jsonl")
        self.assertEqual(len(rows), 56)
        for row, event in zip(rows, events[2:]):
            self.assertEqual(event["episode"], {k: row[k] for k in ("family", "world", "guide", "worksheet")})
        self.assertEqual(self.read("report.json")[0]["cost"]["episodes"], 56)

    def test_abort_without_retry(self):
        def broken(*_):
            raise RuntimeError("backend failed")

        with self.assertRaisesRegex(RuntimeError, "backend failed"):
            self.collect(broken)
        self.assertEqual(self.read("rows.jsonl"), [])
        self.assertEqual([e["status"] for e in self.read("events.jsonl")[2:]], ["aborted", "aborted"])
        self.assertFalse((self.directory / "report.json").exists())

    def test_preflight_rejects_wrong_sha_or_dirty_tree(self):
        commit = self.metadata["runner_commit"]
        for results in (["0" * 40], [commit, " M scripts/check"]):
            with patch.object(runner, "output", side_effect=results), self.assertRaises(ValueError):
                runner.preflight(commit)

    def test_existing_rows_are_preserved(self):
        path = self.directory / "rows.jsonl"
        path.write_text("previous")
        with patch.object(pilot, "server") as server, self.assertRaises(FileExistsError):
            runner.collect(self.directory, self.metadata)
        server.assert_not_called()
        self.assertEqual(path.read_text(), "previous")

    def test_changed_settings_before_server(self):
        for module, key in ((pilot, "SEED"), (pilot, "CONTEXT"), (pilot, "MAX_TOKENS"),
                            (runner.citation_adapter, "DEADLINE_SECONDS"), (citation, "SCHEDULE_SEED")):
            directory = self.directory / key
            directory.mkdir()
            with self.subTest(key=key), patch.object(module, key, 1), patch.object(pilot, "server") as server:
                with self.assertRaisesRegex(ValueError, "execution settings"):
                    runner.collect(directory, self.metadata)
                server.assert_not_called()


if __name__ == "__main__":
    unittest.main()
