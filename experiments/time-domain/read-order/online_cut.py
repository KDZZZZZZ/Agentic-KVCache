"""Bounded refinements of the exact prefix rule, using current estimates only."""

from lazy_prefix import solve as seed_plan
from keep_candidate import repair as by_retention
from fast_candidate import repair as by_read


def solve(jobs, capacity, delta=1):
    """Try at most four additional orders, each derived from the same seed."""
    jobs = tuple(jobs)
    seed = seed_plan(jobs, capacity, delta)
    if not seed.cost:
        return seed
    retained = by_retention(jobs, capacity, delta, seed)
    head = by_read(jobs, capacity, delta, seed)
    return head if head.cost < retained.cost else retained
