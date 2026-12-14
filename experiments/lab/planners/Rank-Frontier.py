"""Rank-Frontier v1. Expose the earliest possible recovery of a missing job."""

import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "time-domain" / "first-action"
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))
import rank_first  # noqa: E402

DEPENDENCIES = rank_first.SOURCES


def frontier(jobs, delta):
    """Only the scoring cohort changes. The executor retains every real deadline."""
    end = min((max(w, (n - r) * delta) for n, r, w, _ in jobs if n > r), default=0)
    return tuple((n, r, 0 if w <= end else w, u) for n, r, w, u in jobs)


def decide(jobs, capacity, delta):
    jobs = tuple(jobs)
    rank_first.lazy_prefix.page._check(jobs, capacity, delta)
    action = rank_first.atomic(frontier(jobs, delta), capacity, delta)
    if action is not None:
        return action
    return rank_first.decide(jobs, capacity, delta)
