"""Require an uninterrupted due completion without eviction."""

import sys
from pathlib import Path

DEPENDENCIES = (
    "../../time-domain/online-feedback/regret_batch.py",
    "../../time-domain/online-feedback/regret_read.py",
    "../../time-domain/online-feedback/batch_cut.py",
    "../../time-domain/read-order/lazy_prefix.py",
    "../../prefix-study/prefix_solver.py",
)
sys.path.insert(0, str((Path(__file__).parent / DEPENDENCIES[0]).resolve().parent))
from regret_batch import decide as plan  # noqa: E402


def decide(jobs, capacity, delta):
    return plan(jobs, capacity, delta, commit=True)
