"""Matched replay of refinements with the frozen CPU executor. Run as a script."""

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

from search import METHODS, ROOT, solve
import replay_trials as rt
import time_solver

CONTROLS = ("Ours", "Full-2", "Return-2")
OUT = ROOT / "results"


def execute(task):
    # The parent adapter keeps the LRU rule and executor policy constant.
    with patch.object(time_solver, "solve_method", solve):
        return rt.execute(task)


def main():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled for validation")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    methods = CONTROLS + METHODS
    cases, manifest = rt.tasks(methods)
    old = ROOT.parent / "results" / "replay_cells.csv"
    paths = [
        ROOT / "replay.py",
        ROOT / "search.py",
        ROOT.parent / "time_solver.py",
        ROOT.parent / "replay_trials.py",
        old,
    ]
    hashes = {p.relative_to(ROOT.parent).as_posix(): rt.digest(p) for p in paths}
    with old.open(encoding="utf-8", newline="") as f:
        reference = {
            (r["dataset"], r["cell"], r["method"]): r
            for r in csv.DictReader(f)
            if r["method"] in CONTROLS
        }
    assert len(reference) == len(cases) * len(CONTROLS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for group in pool.map(execute, cases) for r in group]
    for row in rows:
        if row["method"] in CONTROLS:
            prior = reference.pop((row["dataset"], row["cell"], row["method"]))
            for key, value in row.items():
                if key not in rt.TIMINGS and str(value) != prior[key]:
                    raise AssertionError((row["cell"], row["method"], key, value, prior[key]))
    assert not reference
    assert hashes == {p.relative_to(ROOT.parent).as_posix(): rt.digest(p) for p in paths}
    # Report wins and deltas against the most recent closed-loop baseline.
    controls = {(r["dataset"], r["cell"]): r for r in rows if r["method"] == "Return-2"}
    for row in rows:
        base = controls[row["dataset"], row["cell"]]
        row.update(
            delta_J_us=row["J_us"] - base["J_us"],
            delta_reads=row["read_pages"] - base["read_pages"],
            same_decisions=row["decisions_sha256"] == base["decisions_sha256"],
        )
    summary = []
    for row in rt.summarize(rows, methods):
        base_us = sum(r["J_us"] for (ds, _), r in controls.items() if ds == row["dataset"])
        row["delta_J_us"] = row["sum_J_us"] - base_us
        row["reduction_fraction"] = -row["delta_J_us"] / base_us if base_us else ""
        summary.append(row)
    manifest.update(
        source_sha256=hashes,
        python=sys.version.split()[0],
        comparator="Return-2",
        executor=rt.OPTIONS,
        confirmed=list(CONTROLS),
        cells=len(cases),
        workers=args.workers,
        methods=methods,
        simulations=len(rows),
    )
    OUT.mkdir(exist_ok=True)
    rt.cpu.write_csv(OUT / "replay_cells.csv", rows)
    rt.cpu.write_csv(OUT / "replay_summary.csv", summary)
    (OUT / "replay_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    print(len(rows), "replays,", len(cases) * len(CONTROLS), "prior conditions reproduced")


if __name__ == "__main__":
    main()
