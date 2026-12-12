"""Factorial replay: keep batch 16, allow a smaller feasible speculative read."""

import argparse
import csv
import sys
from copy import deepcopy
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1] / "lab"
sys.path.insert(0, str(LAB))
import engine as e  # noqa: E402
import formal  # noqa: E402
import matrix  # noqa: E402


def run(kind, workers):
    plugins = formal.plans(("Read-only", "Chain-Read"))
    tasks, omitted = formal.grid(kind, additions=plugins)
    grid = {}
    for task in tasks.values():
        spec = task[0]
        if spec["method"] not in ("Ours", *plugins):
            continue
        grid[e.digest(spec)] = task
        fit = deepcopy(task)
        fit[0]["execution"]["fit_prefetch"] = True
        grid[e.digest(fit[0])] = fit
    expected = 197 if kind == "p1c" else 63
    assert len(grid) == expected * 6 and len(omitted) == int(kind == "p1c")
    results = matrix.evaluate(grid, LAB / "cache", workers)
    rows = []
    for key, (spec, _, _) in grid.items():
        name = spec["method"]
        if spec["execution"].get("fit_prefetch"):
            name += " + Fit"
        rows.append(dict(**spec["case"], method=name, key=key, **results[key][1]))
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    with (out / f"fit_{kind}.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for name in dict.fromkeys(r["method"] for r in rows):
        group = [r for r in rows if r["method"] == name]
        print(kind, name, len(group), sum(r["J_us"] for r in group), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("kinds", choices=["p1c", "p1d"], nargs="+")
    args = parser.parse_args()
    formal.check_selection()
    for kind in args.kinds:
        run(kind, args.jobs)
