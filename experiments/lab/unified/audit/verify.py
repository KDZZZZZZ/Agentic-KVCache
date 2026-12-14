"""Verify a distributed run directory, optionally replay all decisions with Python."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

from .metrics import inspect, require
from .parity import parity
from unified.core.events import events
from unified.policies.registry import policy
from unified.protocols.baseline import HERE, ROOT, check_inputs, engine
from unified.protocols.copilot import wave


def verify_cpu(item):
    dest, expected, full = item
    record = json.loads((dest / "finished.json").read_text())
    fp = record["fingerprint"]
    require(engine.digest(fp) == dest.parent.name and fp["input"] == expected["input"], "run key changed")
    require(record["files"] == expected["raw"], "log manifest changed")
    for name, sha in record["files"].items():
        require(engine.sha(dest / name) == sha, "corrupt log " + str(dest / name))
    report = json.loads((dest / "audit.json").read_text())
    require(report["warm"] == expected["warm"], "opening cohort mismatch")
    if full:
        group = wave(expected["pack"], expected["size"])
        require(engine.digest(group) == fp["input"], "wave mismatch")
        current = inspect(events(dest / "events.jsonl.gz"), expected["policy"], group)
        require(current == report, "metrics disagree with raw receipts")
    return dest.parent.name, report


def verify(raw, full=False, workers=1):
    check_inputs()
    out = HERE / "results"
    data = json.loads((out / "manifest.json").read_text())
    host = json.loads((out / "host.json").read_text())
    for sources in (data["sources"], data["report_sources"], host["sources"]):
        for f, sha in sources.items():
            require(engine.sha(ROOT / f) == sha, "source drift: " + f)
    require(engine.sha(out / "summary.csv") == data["summary"], "summary changed")
    tasks = [(raw / "cpu" / key / row["attempt"], row, full) for key, row in data["runs"].items()]
    with ProcessPoolExecutor(workers) as pool:
        reports = dict(pool.map(verify_cpu, tasks))
    with (out / "summary.csv").open() as stream:
        csv_rows = list(csv.DictReader(stream))
    require(len(csv_rows) == 3 * len(reports), "missing cohort")
    for row in csv_rows:
        report = reports[row["run"]]
        for key, value in report["cohorts"][row["cohort"]].items():
            require(row[key] == (str(value) if value is not None else ""), "CSV mismatch")
        require(int(row["decisions_verified"]) == report["parity"], "decision count mismatch")
    for result in host["results"]:
        log = raw / "host" / result["log"]
        require(engine.sha(log) == result["sha256"], "host log changed")
        if full:
            require(parity(events(log), policy(result["policy"])) == result["decisions"], "host parity")
    print(len(tasks), "CPU waves,", sum(r["parity"] for r in reports.values()), "CPU decisions,",
          len(host["results"]), "HiCache checks. Full replay:", full)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    verify(**vars(p.parse_args()))
