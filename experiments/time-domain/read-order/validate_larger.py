"""New synthetic N=8..10 draws. Compare unmodified offline policies to certificates."""

import json
from random import Random
from time import perf_counter_ns

from dual_order import initial, page, solve
from certified_solver import optimize
from evaluate_read import OUT, write

SEED = 594173


def generate():
    rng = Random(SEED)
    for n in (8, 9, 10):
        for case in range(100):
            m, d = rng.randint(2, 12), rng.randint(2, 10)
            spare = m
            jobs = []
            for _ in range(n):
                size = rng.randint(1, m)
                hot = rng.randint(0, min(size, spare))
                spare -= hot
                jobs.append(
                    (size, hot, rng.randint(0, 5 * m * d), rng.randint(0, 2 * m * d))
                )
            rng.shuffle(jobs)
            yield case, tuple(jobs), m, d


def validate():
    for case, jobs, m, d in generate():
        args = jobs, m, d
        row = dict(n=len(jobs), case=case, M=m, delta=d, jobs=json.dumps(jobs))
        t = perf_counter_ns()
        seed = initial(*args)
        row.update(seed=seed.cost, seed_ns=perf_counter_ns() - t)
        modes = ["dual", "recovery", "union"]
        shift = case % 3
        for mode in modes[shift:] + modes[:shift]:
            t = perf_counter_ns()
            plan, work = solve(*args, mode=mode, seed=seed)
            row[mode + "_ns"] = perf_counter_ns() - t
            row[mode] = plan.cost
            row[mode + "_order"] = json.dumps(plan.order)
            row[mode + "_trials"] = work.trials
            assert page.fixed(jobs, m, plan.order, d) == plan
        # Use the ordinary Ours seed, without any output from the new solvers.
        t = perf_counter_ns()
        proof = optimize(*args)
        row.update(
            certified_ns=perf_counter_ns() - t,
            expanded=proof.expanded,
            OPT=proof.lower,
            exact_order=json.dumps(proof.plan.order),
        )
        assert proof.optimal and all(proof.lower <= row[k] <= seed.cost for k in modes)
        yield row


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    OUT.mkdir(exist_ok=True)
    rows = list(validate())
    write("larger.csv", rows)
    for n in (8, 9, 10):
        for name in ("seed", "dual", "recovery", "union"):
            diff = [r[name] - r["OPT"] for r in rows if r["n"] == n]
            print(n, name, diff.count(0), sum(diff), max(diff))
