"""Prospective three-token observation with bounded swap and pressure monitoring."""
import json
from pathlib import Path
import subprocess
import sys
import time

import all_layers
import first_token
import layer_sequence_compare

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
from host_probe import HostProbe
import phase_v1
from swap_monitor import Monitor


TEST = "inspect::joined_zero::observed_layer_sequence"


def observe(command, output, env, commit, timeout, *, validate_phases=None):
    phases = output / "phases.jsonl"
    env = dict(env, TETANUS_PHASE_LOG=str(phases), TETANUS_PHASE_COMMIT=commit)
    deadline = time.monotonic_ns() + timeout * 1_000_000_000
    monitor = Monitor("correctness", deadline)
    probe = HostProbe(output / "host", monitor)
    resources = dict(worker_pid=None, worker_exit_status=None, error=None)

    def poll(pid):
        resources["worker_pid"] = pid
        probe.poll()

    with first_token.termination_guard() as check_stop:
        try:
            try:
                probe.start()
                with (output / "worker.log").open("x") as log:
                    monitor.check_time(time.monotonic_ns())
                    resources["worker_exit_status"] = first_token.launch(
                        command, timeout, check_stop, poll_worker=poll,
                        env=env, stdout=log, stderr=subprocess.STDOUT,
                    )
            except Exception as error:
                # Terminal sampling may itself fail and replace this exception.
                resources["primary_error"] = str(error)
                if isinstance(error, (first_token.ProcessStopped, subprocess.CalledProcessError)):
                    resources["worker_exit_status"] = error.returncode
                    resources["worker_error"] = str(error)
                raise
            finally:
                probe.finish()
            check_stop()
            header, rows = (validate_phases or phase_v1.validate)(phases.read_bytes())
            if (header["commit"] != commit or header["pid"] != resources["worker_pid"]
                    or header["page_bytes"] != probe.page_bytes or header["pool"] is not False):
                raise ValueError("phase header differs from the observed worker")
            resources["phase_count"] = len(rows)
            if any(row["pressure_level"] == 4 for row in rows):
                raise ValueError("critical pressure in phase log")
            check_stop()
        except Exception as error:
            resources["error"] = str(error)
            raise
        finally:
            resources.update(page_bytes=probe.page_bytes, swap_bytes=probe.swap_bytes,
                             flagged=probe.flagged or probe.swap_bytes > 0)
            (output / "resources.json").write_text(json.dumps(resources, indent=2) + "\n")
        check_stop()
    if resources["flagged"]:
        print(f"Flagged system swap increase of {probe.swap_bytes} bytes.", file=sys.stderr)


def main():
    case = {
        "tokens": [0, 42, 42], "positions": [0, 1, 2],
        "partitions": ["3", "1+1+1", "1+2", "2+1"],
        "pool": False, "monitor_mode": "correctness",
    }
    all_layers.capture(__doc__, TEST, "TETANUS_OBSERVATION", layer_sequence_compare,
                       case, require_cpu=False, build_timeout=120, worker_timeout=420,
                       observer=observe)


if __name__ == "__main__":
    main()
