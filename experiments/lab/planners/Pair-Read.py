"""Online Pair-Read with the standard paired soft executor."""

import sys
from pathlib import Path

DEPENDENCIES = (
    "../../time-domain/read-order/replan_candidate.py",
    "../../time-domain/read-order/lazy_prefix.py",
    "../../prefix-study/prefix_solver.py",
)
sys.path.insert(0, str((Path(__file__).parent / DEPENDENCIES[0]).resolve().parent))
from replan_candidate import repair  # noqa: E402
from lazy_prefix import solve  # noqa: E402
from policies import Decision  # noqa: E402


def decide(jobs, capacity, delta):
    p = solve(jobs, capacity, delta)
    p = repair(jobs, capacity, delta, p)
    return Decision(p.order, p.keep, (0,) * len(p.order))
