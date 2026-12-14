"""A one-exchange rule using the same protected prefixes and release times."""

from batch_cut import Decision, solve
from lazy_prefix import page


def choose(jobs, capacity, delta):
    base = solve(jobs, capacity, delta)
    pos = next((p for p, i in enumerate(base.order) if jobs[i][0] > jobs[i][1]), None)
    if pos is None or pos + 1 == len(jobs):
        return base
    h, g = base.order[pos : pos + 2]
    n, r, w, u = jobs[h]
    size, hot, due, use = jobs[g]
    if (
        size <= n
        or not 0 < size - hot <= n - r
        or due > w
        or use != u
        or base.keep[h] != r
        or base.keep[g] != hot
    ):
        return base
    order = list(base.order)
    order[pos], order[pos + 1] = g, h
    trial = page.fixed(jobs, capacity, order, delta)
    if trial.K < base.K:
        return base
    return trial


def decide(jobs, capacity, delta):
    jobs = tuple(jobs)
    plan = choose(jobs, capacity, delta)
    return Decision(plan.order, plan.keep, (0,) * len(jobs))
