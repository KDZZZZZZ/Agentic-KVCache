"""Add two window planners and a one-trial relocation to the paired replay grid."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

from replay_check import HERE, OPTIONS, OUT, cases, rt, solve_with_prefixes
from refinement.search import solve
from relocate import improve

NEW = ("Return-W3", "HotBeam-W3", "Relocate-1")
METHODS = ("Ours", "Relocate", *NEW)
FIELDS = ("J_us", "p99_us", "read_pages", "replans", "plan_cpu_ms", "replay_wall_ms")


def run(task):
    name, (key, sessions, ref) = task
    cap, delta = int(ref["capacity_pages"]), int(ref["page_us"])
    tested = accepted = 0

    def decide(policy, jobs, capacity, step):
        nonlocal tested, accepted
        assert policy == "Ours"
        if name == "Relocate-1":
            seed = solve_with_prefixes(jobs, capacity, step)
            plan, trials = improve(jobs, capacity, step, seed, limit=1)
            assert 0 <= trials <= 1 and plan.cost <= seed.cost
            tested += trials
            accepted += plan.cost < seed.cost
        else:
            plan = solve(name, jobs, capacity, step)
        return rt.Decision(plan.order, plan.keep, (0,) * len(jobs))

    with patch.object(rt.simulator, "decide", decide):
        out = rt.simulator.simulate(sessions, cap, delta, **OPTIONS)
    assert out["peak_pages"] <= cap and out["recoveries"] == len(sessions) * 6
    if name == "Relocate-1" and not accepted:
        for k, v in out.items():
            if k != "events" and k not in rt.TIMINGS:
                assert v == type(v)(ref[k]), (key, k, v, ref[k])
    return (ref["dataset"], key), name, {k: out[k] for k in FIELDS}, tested, accepted


def load(tasks):
    with (OUT / "replay_cells.csv").open(encoding="utf8", newline="") as f:
        archive = {(r["dataset"], r["cell"]): r for r in csv.DictReader(f)}
    rows = {}
    for key, sessions, ref in tasks:
        index = ref["dataset"], key
        saved = archive.pop(index)
        assert len(sessions) == int(saved["n"])
        assert all(saved[k] == ref[k] for k in ("capacity_pages", "page_us"))
        assert all(saved["ours_" + k] == ref[k] for k in FIELDS if k not in rt.TIMINGS)
        row = {
            k: saved[k] for k in ("dataset", "cell", "n", "capacity_pages", "page_us")
        }
        for method in METHODS[:2]:
            for k in FIELDS:
                value = saved[method.lower() + "_" + k]
                row[method + "_" + k] = float(value) if k in rt.TIMINGS else int(value)
        rows[index] = row
    assert not archive and len(rows) == 122
    return rows


def summarize(rows):
    for ds in [*dict.fromkeys(r["dataset"] for r in rows), "all"]:
        group = [r for r in rows if ds == "all" or ds == r["dataset"]]
        for baseline in METHODS[:2]:
            base = sum(r[baseline + "_J_us"] for r in group)
            for name in METHODS:
                delta = [r[name + "_J_us"] - r[baseline + "_J_us"] for r in group]
                tails = [r[name + "_p99_us"] - r[baseline + "_p99_us"] for r in group]
                yield dict(
                    dataset=ds,
                    cases=len(group),
                    baseline=baseline,
                    method=name,
                    sum_J_us=base + sum(delta),
                    reduction_fraction=-sum(delta) / base if base else "",
                    wins=sum(d < 0 for d in delta),
                    ties=delta.count(0),
                    losses=sum(d > 0 for d in delta),
                    p99_lower=sum(d < 0 for d in tails),
                    p99_equal=tails.count(0),
                    p99_higher=sum(d > 0 for d in tails),
                    **{k: sum(r[name + "_" + k] for r in group) for k in FIELDS[2:]},
                )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    inputs = [
        HERE / "relocate.py",
        HERE.parent / "refinement" / "search.py",
        HERE.parent / "time_solver.py",
        OUT / "replay_cells.csv",
    ]
    hashes = [rt.digest(p) for p in inputs]
    tasks = sorted(cases(), key=lambda t: -float(t[2]["plan_cpu_ms"]))
    rows = load(tasks)
    work = [(name, task) for task in tasks for name in NEW]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for key, name, stats, tested, accepted in pool.map(run, work):
            rows[key].update({name + "_" + k: v for k, v in stats.items()})
            if name == "Relocate-1":
                rows[key].update(one_trials=tested, one_accepted=accepted)
    assert hashes == [rt.digest(p) for p in inputs]
    ordered = [rows[key] for key in sorted(rows)]
    rt.cpu.write_csv(OUT / "controls_cells.csv", ordered)
    rt.cpu.write_csv(OUT / "controls_summary.csv", list(summarize(ordered)))
    print(
        f"Verified {len(work)} new runs, {len(rows)} cells with {len(METHODS)} methods."
    )
