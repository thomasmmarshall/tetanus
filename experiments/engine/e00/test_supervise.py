import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
import tempfile
import unittest

import calibrate
from collect import contract
from supervise import ADAPTER, KNOWN_BUILDS, replay, run_series


class Stub:
    def __init__(self, mode=None):
        self.mode = mode
        self.arms = []
        manifest = replay.read_json(replay.MANIFEST)
        build = manifest["llama_cpp"]
        self.provenance = dict(
            build=build["build"], revision=build["revision"], source_revision=next(iter(KNOWN_BUILDS)),
            adapter_sha256="a" * 64, clang="synthetic Clang",
            model_bytes=manifest["model"]["bytes"], model_sha256=manifest["model"]["sha256"],
            argv=["clang", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I", "/fake/include",
                  "-fobjc-arc", "-framework", "Foundation", str(ADAPTER.with_suffix(".m")),
                  "/fake/libllama.dylib", "-o", "/fake/adapter"],
        )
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
        if not (arm == 1 and self.mode == "missing provenance"):
            record = dict(self.provenance, adapter_sha256=f"{arm:064x}",
                          argv=[*self.provenance["argv"][:-1], f"/fake/adapter-{arm}"])
            if arm == 1 and isinstance(self.mode, tuple):
                key, value = self.mode
                record[key] = value
            if arm == 1 and self.mode == "flag drift":
                record["argv"].insert(-3, "-DCHANGED_FLAG")
            (folder / "provenance.json").write_text(json.dumps(record))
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
        for mode, error in [
            ("exit", ValueError), ("counter", ValueError), ("receipt", FileNotFoundError),
            ("missing provenance", FileNotFoundError), (("model_sha256", "bad"), ValueError),
            (("source_revision", "bad"), ValueError), (("adapter_sha256", "bad"), ValueError),
            (("argv", ["clang"]), ValueError),
        ]:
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

    def test_valid_looking_build_drift_stops_before_next_arm(self):
        for mode, field in [("flag drift", "compiler_argv"), (("clang", "different valid Clang"), "clang")]:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary) / "new"
                stub = Stub(mode)
                with self.assertRaisesRegex(ValueError, rf"compiler provenance changed\.{field}"):
                    run_series(root, Path("synthetic.gguf"), {"synthetic": True}, stub)
                self.assertEqual(len(stub.arms), 2)
                self.assertTrue((root / stub.arms[1] / "provenance.json").exists())
                self.assertFalse((root / "calibration.csv").exists())

    def test_sigterm_reaps_real_synthetic_child_and_logs_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = base / "series"
            fake = base / "fake.py"
            fake.write_text(
                "import os, sys, time\nfrom pathlib import Path\n"
                "folder = Path(sys.argv[1]); folder.mkdir()\n"
                "(folder / 'pid').write_text(str(os.getpid()))\n"
                "time.sleep(60)\n"
            )
            script = (
                "import sys\nfrom pathlib import Path\n"
                f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})\n"
                "import supervise\n"
                f"supervise.ADAPTER = Path({str(fake)!r})\n"
                f"supervise.run_series(Path({str(root)!r}), Path('unused.gguf'), {{}})\n"
            )
            with subprocess.Popen([sys.executable, "-B", "-c", script], stderr=subprocess.DEVNULL) as parent:
                pid = None
                try:
                    deadline = time.monotonic() + 10
                    while pid is None and time.monotonic() < deadline:
                        marker = next(root.glob("*/pid"), None)
                        if marker and marker.read_text().strip():
                            pid = int(marker.read_text())
                        else:
                            time.sleep(0.02)
                    self.assertIsNotNone(pid, "synthetic child never started")
                    parent.send_signal(signal.SIGTERM)
                    self.assertNotEqual(parent.wait(timeout=5), 0)
                    with self.assertRaises(ProcessLookupError):
                        os.kill(pid, 0)
                    states = [json.loads(line) for line in (root / "arms.jsonl").read_text().splitlines()]
                    self.assertEqual([row["state"] for row in states], ["started", "failed"])
                    self.assertIn("SIGTERM", states[-1]["error"])
                finally:
                    if parent.poll() is None:
                        parent.kill()
                    if pid is not None:
                        try:
                            os.killpg(pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass


if __name__ == "__main__":
    unittest.main()
