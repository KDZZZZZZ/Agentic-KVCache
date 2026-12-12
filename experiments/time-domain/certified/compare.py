"""Compare certified search with archived orders on the four previously scored sets.

Only optimize() or descend() is timed. Archive loading, heuristic construction and
independent validation are excluded. Rotate invocation order across snapshots.
"""

import csv
import json
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

from certified_solver import optimize, page
from relocate import descend
from timetable import feasible_retention, waiting_area

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "refinement" / "results"
OUT = HERE / "results"
COUNTS = {"random180": 180, "stress288": 288, "archive1000": 1000, "fresh900": 900}
BASELINES = ("Ours", "HotBeam-W3")
RUNS = (
    ("hot_conditioned", "HotBeam-W3", True),
    ("hot_plain", "HotBeam-W3", False),
    ("hot_split", "HotBeam-W3", "split"),
    ("ours_conditioned", "Ours", True),
)


def read(path):
    with path.open(encoding="utf8", newline="") as stream:
        yield from csv.DictReader(stream)


def write(name, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def inputs():
    archive = {}
    for row in read(ARCHIVE / "plans.csv"):
        if row["method"] in BASELINES:
            key = row["dataset"], int(row["case"]), row["method"]
            assert key not in archive, key
            archive[key] = row
    for path in (HERE.parent / "results" / "instances.csv", ARCHIVE / "fresh.csv"):
        for row in read(path):
            ds, case = row.get("dataset", "fresh900"), int(row["case"])
            jobs = tuple(map(tuple, json.loads(row["jobs"])))
            m, d, opt = int(row["capacity"]), int(row["delta"]), int(row["OPT"])
            seeds = {}
            for name in BASELINES:
                ref = archive.pop((ds, case, name))
                plan = page.fixed(jobs, m, json.loads(ref["order"]), d)
                assert ref["seed"] == row.get("seed", "") and int(ref["OPT"]) == opt
                assert plan.cost == int(ref["ordered_J"]) >= opt
                assert plan.keep == tuple(json.loads(ref["keep"]))
                seeds[name] = plan
            yield ds, case, jobs, m, d, opt, seeds
    assert not archive, "Unmatched warm starts"


def compare(index, snapshot):
    ds, case, jobs, m, d, opt, seeds = snapshot
    row = dict(dataset=ds, case=case, n=len(jobs), OPT=opt)
    row.update({name: seed.cost for name, seed in seeds.items()})
    for method, name in (("ours_move", "Ours"), ("hot_move", "HotBeam-W3")):
        start = perf_counter_ns()
        moved, passes, trials = descend(jobs, m, d, seeds[name])
        row[method + "_ns"] = perf_counter_ns() - start
        row[method] = moved.cost
        row[method + "_passes"] = passes
        row[method + "_trials"] = trials
        row[method + "_order"] = json.dumps(moved.order)
        assert opt <= moved.cost <= seeds[name].cost
        assert moved == page.fixed(jobs, m, moved.order, d)
    offset = index % len(RUNS)
    for label, name, enabled in RUNS[offset:] + RUNS[:offset]:
        order = seeds[name].order
        start = perf_counter_ns()
        # Compare the three bounds on the same unmodified HotBeam-W3 seed.
        # The integrated solver starts from Ours and includes descent.
        result = optimize(
            jobs, m, d, order=order, conditioned=enabled, refine=name == "Ours"
        )
        elapsed = perf_counter_ns() - start
        plan = result.plan
        assert result.optimal and result.lower == plan.cost == opt, (
            ds,
            case,
            label,
            result,
        )
        assert plan == page.fixed(jobs, m, plan.order, d)
        assert plan.K in feasible_retention(jobs, m, plan.starts, d)
        assert waiting_area(jobs, plan.starts) == opt
        row[label] = plan.cost
        row[label + "_lower"] = result.lower
        row[label + "_expanded"] = result.expanded
        row[label + "_dominated"] = result.dominated
        row[label + "_ns"] = elapsed
        row[label + "_order"] = json.dumps(plan.order)
    return row


def summarize(rows):
    for ds in COUNTS:
        group = [r for r in rows if r["dataset"] == ds]
        opt = sum(r["OPT"] for r in group)
        for label in (*BASELINES, "ours_move", "hot_move", *(run[0] for run in RUNS)):
            expanded = (
                [r[label + "_expanded"] for r in group]
                if label + "_expanded" in group[0]
                else []
            )
            cost = sum(r[label] for r in group)
            yield dict(
                dataset=ds,
                method=label,
                cases=len(group),
                hits=sum(r[label] == r["OPT"] for r in group),
                sum_J=cost,
                sum_OPT=opt,
                gap=cost - opt,
                sum_expanded=sum(expanded) if expanded else "",
                max_expanded=max(expanded, default=""),
                total_ms=sum(r[label + "_ns"] for r in group) / 1e6
                if label not in BASELINES
                else "",
            )


def main():
    if not __debug__:
        raise RuntimeError("Validation requires Python assertions")
    rows = [compare(i, snapshot) for i, snapshot in enumerate(inputs())]
    assert Counter(r["dataset"] for r in rows) == COUNTS
    OUT.mkdir(exist_ok=True)
    write("comparison.csv", rows)
    write("summary.csv", list(summarize(rows)))
    print(f"Verified {len(rows)} snapshots and {len(rows) * len(RUNS)} certificates.")


if __name__ == "__main__":
    main()
