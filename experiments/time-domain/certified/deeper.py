"""Increase the expansion budget for every N=8 and N=16 warm snapshot."""

import json
from time import perf_counter_ns

from trace_check import OUT, optimize, page, rt, snapshots, solve_with_prefixes

LIMIT = 65_536


def run():
    for dataset, cell, turn, jobs, m, d in snapshots():
        if len(jobs) > 16:
            continue
        seed = solve_with_prefixes(jobs, m, d)
        start = perf_counter_ns()
        result = optimize(jobs, m, d, order=seed.order, max_expansions=LIMIT)
        elapsed = perf_counter_ns() - start
        plan = result.plan
        if result.expanded >= 4096:
            print(
                dataset,
                cell,
                turn,
                result.expanded,
                result.lower,
                plan.cost,
                flush=True,
            )
        assert result.lower <= plan.cost <= seed.cost
        assert plan == page.fixed(jobs, m, plan.order, d)
        assert (
            result.lower
            <= page.replay(jobs, m, plan.order, plan.keep, d)[0]
            <= plan.cost
        )
        yield dict(
            dataset=dataset,
            cell=cell,
            turn=turn,
            n=len(jobs),
            limit=LIMIT,
            ours_us=seed.cost,
            lower_us=result.lower,
            plan_us=plan.cost,
            optimal=int(result.optimal),
            expanded=result.expanded,
            dominated=result.dominated,
            elapsed_ns=elapsed,
            order=json.dumps(plan.order),
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python assertions")
    OUT.mkdir(exist_ok=True)
    rows = list(run())
    assert len(rows) == 144
    rt.cpu.write_csv(OUT / "deeper.csv", rows)
    for n in (8, 16):
        group = [r for r in rows if r["n"] == n]
        print(
            n,
            len(group),
            "certificates",
            sum(r["optimal"] for r in group),
            "positive",
            sum(r["ours_us"] > 0 for r in group),
        )
