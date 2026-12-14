"""Repeat an existing 256-wave protocol with process read/write counters at its three barriers."""
import json
from pathlib import Path
import sys
from time import monotonic_ns
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from p3b_scale.demand import aligned, resident  # noqa: E402

suite = resident.runner.gpu_suite
original = suite.attempt
reference = resident.extend.reference


def design(key):
    data = reference(key)
    data["io_observer"] = resident.lab.sha(Path(__file__))
    return data


def observe(row, opts, config):
    import psutil

    snapshots = []

    def counters(pid):
        root = psutil.Process(pid)
        values = {}
        for process in [root, *root.children(recursive=True)]:
            try:
                values[str(process.pid)] = process.io_counters()._asdict()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        snapshots.append(dict(at_ns=monotonic_ns(), owner=str(pid), values=values))
        return {pid: counts["read_bytes"] for pid, counts in values.items()}

    with patch.object(suite, "server_io", counters):
        outcome = original(row, opts, config)
    path = opts.output / row["run_id"] / "attempt-001" / "process_io.json"
    with path.open("x") as stream:
        json.dump(dict(run=row["run_id"], observer=resident.lab.sha(Path(__file__)),
                       snapshots=snapshots), stream, indent=2)
    return outcome


def main():
    with patch.object(suite, "attempt", observe), patch.object(resident.extend, "reference", design):
        if "--dynamic" in sys.argv:
            sys.argv.remove("--dynamic")
            resident.main()
        else:
            aligned.main()


if __name__ == "__main__":
    main()
