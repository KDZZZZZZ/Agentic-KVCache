"""Canonical, zero ordered delay for every return vector at fixed use estimates."""

from batch_cut import Decision, recut, solve
from risk_bounds import floor


def protected(jobs, capacity, delta, base, *, full=True, immediate=False, batch=16):
    """Use the original decision if no nominal room exists. Never trim eagerly."""
    if type(batch) is not int or batch < 1:
        raise ValueError("batch must be a positive integer")
    if not base.cost or base.L >= base.U or batch == 1:
        return base.keep
    if full and base.K < sum(j[1] for j in jobs):
        return base.keep
    lower = tuple((n, r, 0, u) for n, r, _, u in jobs)
    args = lower, capacity, delta, base.order, base.keep
    limit = floor(*args)
    if immediate:
        limit = max(limit, floor(*args, immediate=True))
    return recut(jobs, base, min(batch, base.K - limit + 1))


def decide(jobs, capacity, delta, *, full=True, immediate=False):
    jobs = tuple(jobs)
    base = solve(jobs, capacity, delta)
    keep = protected(jobs, capacity, delta, base, full=full, immediate=immediate)
    return Decision(base.order, keep, (0,) * len(jobs))
