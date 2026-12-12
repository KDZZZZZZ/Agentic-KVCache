"""Rank-Path in the paired soft online executor."""

import sys
from pathlib import Path

DEPENDENCIES = (
    "../../time-domain/read-order/endpoint_suffix.py",
    "../../time-domain/read-order/lazy_prefix.py",
    "../../prefix-study/prefix_solver.py",
)
sys.path.insert(0, str((Path(__file__).parent / DEPENDENCIES[0]).resolve().parent))
from endpoint_suffix import merged_bound, path  # noqa: E402
from policies import Decision  # noqa: E402


def decide(jobs, capacity, delta):
    p = path(jobs, capacity, delta, bound=merged_bound)
    return Decision(p.order, p.keep, (0,) * len(p.order))
