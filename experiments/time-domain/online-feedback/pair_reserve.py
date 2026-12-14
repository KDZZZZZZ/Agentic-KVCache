"""Reserve room for two reads and the size difference before an adjacent exchange."""

from batch_cut import Decision, solve
from lazy_prefix import page


def choose(jobs, capacity, delta):
    base = solve(jobs, capacity, delta)
    order = base.order
    pos = next((p for p, i in enumerate(order) if jobs[i][0] > jobs[i][1]), None)
    if pos is None or pos + 1 == len(jobs):
        return base
    h, g = order[pos : pos + 2]
    n, r, w, u = jobs[h]
    size, hot, due, use = jobs[g]
    x = n - r
    if (
        x > 16
        or size <= n
        or not 0 < size - hot <= x
        or due > w
        or use != u
        or base.keep[h] != r
        or base.keep[g] != hot
    ):
        return base
    if capacity - sum(j[1] for j in jobs) >= x or capacity - base.K < 2 * x + size - n:
        return base
    swapped = order[:pos] + (g, h) + order[pos + 2 :]
    trial = page.fixed(jobs, capacity, swapped, delta)
    return trial if trial.K >= base.K else base


def decide(jobs, capacity, delta):
    jobs = tuple(jobs)
    p = choose(jobs, capacity, delta)
    return Decision(p.order, p.keep, (0,) * len(jobs))
