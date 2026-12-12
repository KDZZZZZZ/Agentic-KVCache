"""Reoptimize Ours at fixed last-read order, then lift back to recovery order."""

import sys
from pathlib import Path

DEPENDENCIES = (
    "../../time-domain/read-order/read_order.py",
    "../../time-domain/time_solver.py",
    "../../prefix-study/prefix_solver.py",
)
sys.path.insert(0, str((Path(__file__).parent / DEPENDENCIES[0]).resolve().parent))
from read_order import project  # noqa: E402
from time_solver import solve_with_prefixes  # noqa: E402
from policies import Decision  # noqa: E402


def decide(jobs, capacity, delta):
    seed = solve_with_prefixes(jobs, capacity, delta)
    plan = project(jobs, capacity, delta, seed)
    return Decision(plan.order, plan.keep, (0,) * len(jobs))
