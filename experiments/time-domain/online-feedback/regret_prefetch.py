"""Dual of due-first minimax: finish a short speculative read in one batch."""

from batch_cut import Decision, solve
from lazy_prefix import page


def choose(jobs, capacity, delta):
    base = solve(jobs, capacity, delta)
    if not base.cost or capacity <= max(j[0] for j in jobs):
        return base
    missing = [n - r for n, r, _, _ in jobs]
    pos = next((p for p, i in enumerate(base.order) if missing[i]), None)
    if pos is None:
        return base
    h = base.order[pos]
    x = missing[h]
    if jobs[h][2] or x < 3:
        return base
    candidates = (
        i
        for i in base.order[pos + 1 :]
        if jobs[i][2] and 0 < missing[i] < 16 and 2 * missing[i] < x
    )
    g = min(
        candidates,
        key=lambda i: (max(jobs[i][2], delta * missing[i]), missing[i]),
        default=None,
    )
    if g is None:
        return base
    y = missing[g]
    order = list(base.order)
    order.remove(g)
    order.insert(pos, g)
    trial = page.fixed(jobs, capacity, order, delta)
    margin = (min(16, x - y) - y) * delta
    if trial.cost > base.cost + margin or trial.K < base.K:
        return base
    free = capacity - sum(job[1] for job in jobs)
    exposed = sum(jobs[i][1] - trial.keep[i] for i in order[pos + 1 :])
    if free + exposed < y:
        return base

    def immediate(p):
        return page.replay(jobs, capacity, p.order, p.keep, delta)[0]

    if immediate(trial) > immediate(base) + margin:
        return base
    return trial


def decide(jobs, capacity, delta):
    jobs = tuple(jobs)
    plan = choose(jobs, capacity, delta)
    return Decision(plan.order, plan.keep, (0,) * len(jobs))
