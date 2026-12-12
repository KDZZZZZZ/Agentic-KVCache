"""Planner plug-in for experiments/lab/bench.py. One extra exact order at most."""

import sys
from pathlib import Path

DEPENDENCIES = (
    "relocate.py",
    "../time_solver.py",
    "../../prefix-study/prefix_solver.py",
)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from relocate import improve  # noqa: E402
from time_solver import solve_with_prefixes  # noqa: E402
from policies import Decision  # noqa: E402


def decide(jobs, capacity, delta):
    seed = solve_with_prefixes(jobs, capacity, delta)
    plan, _ = improve(jobs, capacity, delta, seed, limit=1)
    return Decision(plan.order, plan.keep, (0,) * len(jobs))
