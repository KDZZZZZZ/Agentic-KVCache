"""Only accept a new order if it also improves immediate wait without extra reads."""

import sys
from pathlib import Path

DEPENDENCIES = (
    "../../time-domain/read-order/read_guard.py",
    "../../time-domain/read-order/read_order.py",
    "../../time-domain/read-order/chain_read.py",
    "../../time-domain/certified/relocate.py",
    "../../time-domain/time_solver.py",
    "../../prefix-study/prefix_solver.py",
)
sys.path.insert(0, str((Path(__file__).parent / DEPENDENCIES[0]).resolve().parent))
from read_guard import solve  # noqa: E402
from policies import Decision  # noqa: E402


def decide(jobs, capacity, delta):
    plan = solve(jobs, capacity, delta)
    return Decision(plan.order, plan.keep, (0,) * len(jobs))
