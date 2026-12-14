"""Minimax two-read choice with bounded ordered and immediate cost increases."""

from batch_cut import Decision, solve
from lazy_prefix import page


def choose(jobs, capacity, delta):
    return refine(jobs, capacity, delta, solve(jobs, capacity, delta))


def refine(jobs, capacity, delta, base):
    if not base.cost or capacity <= max(j[0] for j in jobs):
        return base
    missing = [n - r for n, r, _, _ in jobs]
    order = base.order
    h = next((i for i in order if missing[i]), None)
    if h is None or not jobs[h][2]:
        return base
    due = (i for i in order if missing[i] and not jobs[i][2])
    g = min(due, key=missing.__getitem__, default=None)
    if g is None or missing[g] >= 2 * missing[h]:
        return base
    moves = list(order)
    moves.remove(g)
    moves.insert(moves.index(h), g)
    trial = page.fixed(jobs, capacity, moves, delta)
    budget = max(0, missing[g] - missing[h]) * delta
    if trial.K < base.K or trial.cost > base.cost + budget:
        return base

    def immediate(p):
        return page.replay(jobs, capacity, p.order, p.keep, delta)[0]

    if immediate(trial) > immediate(base) + budget:
        return base
    return trial


def decide(jobs, capacity, delta):
    jobs = tuple(jobs)
    plan = choose(jobs, capacity, delta)
    return Decision(plan.order, plan.keep, (0,) * len(jobs))
