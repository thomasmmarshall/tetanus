import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import cli_pair as pair


def row(ns, token=0):
    return dict(prefill_ns=ns, decode_ns=ns, tokens=[token]*16, warmup=False)


def output(first, second):
    return (json.dumps(first) + "\n" + json.dumps(second) + "\n").encode()


class Paired(unittest.TestCase):
    def test_exclude_warmup_and_reject_drift(self):
        first = dict(row(999), warmup=True)
        self.assertEqual(pair.trials(output(first, row(5))), row(5))
        for bad in [first, row(True), row(0), row(1, 151936), row(1, 1),
                    dict(row(1), tokens=[0]*15), dict(row(1), warmup=0)]:
            with self.assertRaises(ValueError):
                pair.trials(output(first, bad))
        raw = output(first, row(1))
        for bad in [raw[:-1], raw+raw, raw.replace(b'{', b'{"tokens":[],')]:
            with self.assertRaises(ValueError):
                pair.trials(bad)

    def test_rank_interval_sign_and_disagreement(self):
        blocks = [dict(llama=row(i, 1), tetanus=row(1)) for i in range(2, 14)]
        report = pair.analyze(blocks)
        self.assertEqual(report["interval"], [4, 11])
        self.assertEqual(report["median_ratio"], 7.5)
        self.assertEqual(report["p"], 2/4096)
        self.assertEqual(report["matches"], 0)
        with self.assertRaises(ValueError):
            pair.analyze(blocks[:-1])
        self.assertEqual(pair.analyze([dict(llama=row(1), tetanus=row(1))]*12)["p"], 1)

    def test_fresh_processes_and_order(self):
        raw = output(dict(row(2), warmup=True), row(1))
        command = [sys.executable, "-c", f"import sys; sys.stdout.buffer.write({raw!r})"]
        with tempfile.TemporaryDirectory() as tmp:
            probe = Mock(swap_bytes=0)
            result = pair.arm(command, Path(tmp)/"test", probe, lambda: None)
            self.assertEqual(result, dict(row(1), swap_bytes=0))
            self.assertEqual(probe.sample.call_count, 2)
            with patch.object(pair, "launch", side_effect=lambda *a, **kw: kw["stdout"].write(b"abc")), \
                    patch.object(pair, "pin", return_value=dict(bytes=3, sha256="abc")), \
                    patch.object(pair, "arm", return_value=row(1)) as arm:
                model = Path(tmp)/"model"
                model.write_bytes(b"abc")
                pair.run(Path(tmp), dict(llama="L", tetanus="T"), model, probe,
                         lambda: None, ["tetanus", "llama"])
                self.assertEqual([call.args[0] for call in arm.call_args_list], list("TLLT"))


if __name__ == "__main__":
    unittest.main()
