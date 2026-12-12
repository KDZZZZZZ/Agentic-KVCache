"""Verify theory-derived policies on archived cases, new N=7 draws and real snapshots."""

import csv
import json
import random
from collections import Counter

from area_guard import dominates, solve as area
from chain_read import (
    HERE,
    improve,
    page,
    project,
    relocate,
    solve as chain,
    solve_with_prefixes,
)
from check_policy import random_case
from read_guard import solve as guarded
from relocate import descend
from trace_check import heuristic, snapshots

OUT = HERE / "results"
SEED = 731921


def inputs():
    for path in (
        HERE.parent / "results/instances.csv",
        HERE.parent / "refinement/results/fresh.csv",
    ):
        with path.open(encoding="utf8", newline="") as stream:
            for r in csv.DictReader(stream):
                yield (
                    r.get("dataset", "fresh900"),
                    r["case"],
                    tuple(map(tuple, json.loads(r["jobs"]))),
                    int(r["capacity"]),
                    int(r["delta"]),
                    int(r["OPT"]),
                )
    rng = random.Random(SEED)
    n = 0
    while n < 200:
        jobs, cap, d = random_case(rng)
        if len(jobs) == 7:
            yield "seven200", n, tuple(jobs), cap, d, page.exact(jobs, cap, d).cost
            n += 1
    for ds, key, turn, jobs, cap, d in snapshots():
        yield "trace244", f"{ds}/{key}/{turn}", jobs, cap, d, None


def evaluate(dataset, case, jobs, cap, d, opt):
    args = jobs, cap, d
    seed = solve_with_prefixes(*args)
    one = improve(*args, seed, limit=1)[0]
    tight = relocate(*args, seed, guard=False)
    both = relocate(*args, seed)
    result = chain(*args)
    read_guard = guarded(*args)
    area_guard = area(*args)
    assert result.cost <= both.cost == min(tight.cost, one.cost) <= seed.cost
    assert read_guard.K >= seed.K
    plans = {
        "Ours": seed,
        "Read-only": project(*args, seed),
        "Relocate-1": one,
        "Chain-1": tight,
        "Chain-2": both,
        "Chain-Read": result,
        "Read-Guard": read_guard,
        "Area-Guard": area_guard,
        "Relocate": descend(*args, seed)[0],
        "HotBeam-W3": heuristic("HotBeam-W3", *args),
    }
    out = dict(dataset=dataset, case=case, n=len(jobs), M=cap, delta=d, OPT=opt)
    initial_wait, starts, _ = page.replay(jobs, cap, seed.order, seed.keep, d)
    for name, plan in plans.items():
        assert plan == page.fixed(jobs, cap, plan.order, d)
        assert opt is None or plan.cost >= opt
        wait, actual, _ = page.replay(jobs, cap, plan.order, plan.keep, d)
        assert (opt is None or wait >= opt) and wait <= plan.cost
        if name in ("Area-Guard", "Read-Guard") and plan != seed:
            assert plan.cost < seed.cost and wait < initial_wait
        if name == "Area-Guard":
            assert dominates(actual, starts)
        out[name] = plan.cost
        out[name + "_immediate"] = wait
        out[name + "_K"] = plan.K
    return out


def summarize(rows):
    names = [name for name in rows[0] if name + "_K" in rows[0]]
    counts = Counter(r["dataset"] for r in rows)
    assert counts == dict(
        random180=180,
        stress288=288,
        archive1000=1000,
        fresh900=900,
        seven200=200,
        trace244=244,
    )
    for dataset in counts:
        group = [r for r in rows if r["dataset"] == dataset]
        opt = None if dataset == "trace244" else sum(r["OPT"] for r in group)
        for name in names:
            yield dict(
                dataset=dataset,
                method=name,
                cases=len(group),
                hits=None if opt is None else sum(r[name] == r["OPT"] for r in group),
                sum_F=sum(r[name] for r in group),
                sum_OPT=opt,
                sum_immediate=sum(r[name + "_immediate"] for r in group),
                sum_K=sum(r[name + "_K"] for r in group),
                wins=sum(r[name] < r["Relocate-1"] for r in group),
                ties=sum(r[name] == r["Relocate-1"] for r in group),
                losses=sum(r[name] > r["Relocate-1"] for r in group),
            )


def write(file, rows):
    with (OUT / file).open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    OUT.mkdir(exist_ok=True)
    rows = [evaluate(*case) for case in inputs()]
    summary = list(summarize(rows))
    write("snapshots.csv", rows)
    write("summary.csv", summary)
    print(
        "Checked",
        len(rows),
        "snapshots across",
        len(summary),
        "method/sample combinations.",
    )
