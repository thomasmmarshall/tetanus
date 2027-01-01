import json
from pathlib import Path
import tempfile
import unittest

import calibrate
from collect import contract
from supervise import run_series


class Stub:
    def __init__(self, mode=None):
        self.mode = mode
        self.arms = []
        self.contracts = {name: json.dumps(contract(name)) for name in ("pp512", "tg128")}

    def __call__(self, argv, log):
        folder = Path(argv[3])
        workload = argv[7]
        arm = len(self.arms)
        self.arms.append(folder.name)
        folder.mkdir()
        log.write_text("synthetic launcher diagnostic\n")
        if arm == 1 and self.mode == "exit":
            return 3
        with (folder / "requests.jsonl").open("x") as timings, (
            folder / "environment.jsonl"
        ).open("x") as environment:
            for request in range(6):
                index = 6 * arm + request
                common = dict(workload=workload, request=request)
                before = int(index > 0)
                if arm == 1 and self.mode == "counter":
                    before = 0
                print(json.dumps(dict(common, status="ok", elapsed_ns=100, page_size=16384,
                                      peak_rss_bytes=4000, phys_footprint_bytes=2000,
                                      peak_phys_footprint_bytes=3000, swap_before_pages=1,
                                      swap_after_pages=1, outer_swap_page_size=16384,
                                      outer_swap_before_pages=before, outer_swap_after_pages=1)),
                      file=timings)
                print(json.dumps(dict(common, before_ns=200 * index + 1, after_ns=200 * index + 150,
                                      thermal_before="nominal", thermal_after="fair",
                                      pressure_before="normal", pressure_after="elevated" if index == 2 else "normal",
                                      interrupted=False, process_id=arm + 1)), file=environment)
                if arm != 1 or self.mode != "receipt" or request:
                    (folder / f"receipt-{request}.json").write_text(self.contracts[workload])
        return 0


class Supervisor(unittest.TestCase):
    def test_complete_frozen_schedule_preserves_flags(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "new"
            stub = Stub()
            run_series(root, Path("synthetic.gguf"), {"synthetic": True}, stub)
            self.assertEqual(stub.arms, ["-".join(key[:3]) for key in calibrate.schedule() if key[3] == "0"])
            self.assertEqual(len(stub.arms), 40)
            result = json.loads((root / "calibration.json").read_text())
            self.assertEqual(len(result["pp512"]["flags"]), 2)
            self.assertFalse(result["pp512"]["ready"])
            self.assertTrue(result["tg128"]["ready"])

    def test_failure_preserves_evidence_and_never_launches_next_arm(self):
        for mode, error in [("exit", ValueError), ("counter", ValueError), ("receipt", FileNotFoundError)]:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary) / "new"
                stub = Stub(mode)
                with self.assertRaises(error):
                    run_series(root, Path("synthetic.gguf"), {"synthetic": True}, stub)
                self.assertEqual(len(stub.arms), 2)
                self.assertTrue((root / stub.arms[1]).is_dir())
                self.assertTrue((root / f"{stub.arms[1]}.launcher.log").exists())
                state = [json.loads(line)["state"] for line in (root / "arms.jsonl").read_text().splitlines()]
                self.assertEqual(state, ["started", "validated", "started", "failed"])
                self.assertFalse((root / "calibration.csv").exists())


if __name__ == "__main__":
    unittest.main()
