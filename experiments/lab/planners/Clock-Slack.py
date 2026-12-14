"""Require both reads to fit before the predicted return and keep the same K."""

import sys
from pathlib import Path

DEPENDENCIES = (
    "../../time-domain/online-feedback/clock_prefix.py",
    "../../time-domain/online-feedback/batch_cut.py",
    "../../time-domain/read-order/lazy_prefix.py",
    "../../prefix-study/prefix_solver.py",
)
sys.path.insert(0, str((Path(__file__).parent / DEPENDENCIES[0]).resolve().parent))
from clock_prefix import decide as plan  # noqa: E402


def decide(jobs, capacity, delta):
    return plan(jobs, capacity, delta, preserve_head=True)
