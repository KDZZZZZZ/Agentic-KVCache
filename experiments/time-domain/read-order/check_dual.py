"""Compare last-read/recovery neighborhoods at the same two-edit depth."""

import csv
import json
from random import Random
from time import perf_counter_ns

from dual_order import initial, page, solve
from evaluate_read import HERE, OUT, SEED, random_case, write


def cases():
    # All methods start with identical plans and receive no optimum as input.
    with (HERE.parent / "refinement/results/fresh.csv").open(encoding="utf8") as stream:
        for r in csv.DictReader(stream):
            yield (
                "fresh900",
                int(r["case"]),
                tuple(map(tuple, json.loads(r["jobs"]))),
                int(r["capacity"]),
                int(r["delta"]),
            )
    rng = Random(SEED)
    i = 0
    while i < 200:
        jobs, m, d = random_case(rng)
        if len(jobs) == 7:
            yield "seven200", i, tuple(jobs), m, d
            i += 1


def compare():
    with (OUT / "snapshots.csv").open(encoding="utf8") as f:
        optima = {
            (r["dataset"], r["case"]): int(r["OPT"])
            for r in csv.DictReader(f)
            if r["OPT"]
        }
    modes = ["dual", "recovery", "union"]
    for ds, case, jobs, m, d in cases():
        args = jobs, m, d
        start = perf_counter_ns()
        seed = initial(*args)
        row = dict(
            dataset=ds, case=case, seed=seed.cost, seed_ns=perf_counter_ns() - start
        )
        shift = case % 3
        for mode in modes[shift:] + modes[:shift]:
            start = perf_counter_ns()
            plan, work = solve(*args, seed=seed, mode=mode)
            row[mode + "_ns"] = perf_counter_ns() - start
            row[mode] = plan.cost
            row[mode + "_order"] = json.dumps(plan.order)
            for k, value in vars(work).items():
                row[mode + "_" + k] = value
            assert plan == page.fixed(jobs, m, plan.order, d)
        row["OPT"] = optima[ds, str(case)]
        assert all(row["OPT"] <= row[n] <= seed.cost for n in modes)
        yield row


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    rows = list(compare())
    assert len(rows) == 1100
    write("dual.csv", rows)
    for ds in ("fresh900", "seven200"):
        group = [r for r in rows if r["dataset"] == ds]
        for n in ("seed", "dual", "recovery", "union"):
            print(ds, n, sum(r[n] == r["OPT"] for r in group), sum(r[n] for r in group))
