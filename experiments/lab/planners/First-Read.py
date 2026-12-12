"""Only lift if the next missing request changes and both snapshot waits fall."""

import sys
from pathlib import Path

DEPENDENCIES = (
    "../../time-domain/read-order/read_order.py",
    "../../time-domain/time_solver.py",
    "../../prefix-study/prefix_solver.py",
)
sys.path.insert(0, str((Path(__file__).parent / DEPENDENCIES[0]).resolve().parent))
from read_order import page, project  # noqa: E402
from time_solver import solve_with_prefixes  # noqa: E402
from policies import Decision  # noqa: E402


def decide(jobs, capacity, delta):
    def first(plan):
        # In paired soft execution the original resident vector is still live.
        return next((i for i in plan.order if jobs[i][0] > jobs[i][1]), None)

    def wait(plan):
        return page.replay(jobs, capacity, plan.order, plan.keep, delta)[0]

    seed = solve_with_prefixes(jobs, capacity, delta)
    candidate = project(jobs, capacity, delta, seed)
    if first(candidate) != first(seed) and wait(candidate) < wait(seed):
        seed = candidate
    return Decision(seed.order, seed.keep, (0,) * len(jobs))
