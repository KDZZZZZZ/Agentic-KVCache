"""Use the original ordered clock to protect every intervening hot request."""

from batch_cut import Decision, solve
from lazy_prefix import page


def choose(jobs, capacity, delta, *, preserve_head=False):
    base = solve(jobs, capacity, delta)
    if not base.cost or capacity <= max(j[0] for j in jobs):
        return base
    order = base.order
    missing = [n - r for n, r, _, _ in jobs]
    pos = next((p for p, i in enumerate(order) if missing[i]), None)
    if pos is None or not jobs[order[pos]][2]:
        return base
    h = order[pos]
    due = (i for i in order if missing[i] and not jobs[i][2])
    g = min(due, key=missing.__getitem__, default=None)
    if g is None:
        return base
    x, y = missing[h], missing[g]
    end = order.index(g)
    middle = order[pos + 1 : end]
    if y > x or any(missing[i] for i in middle):
        return base
    if preserve_head and jobs[h][2] < (x + y) * delta:
        return base
    if middle and base.starts[middle[0]] < (x + y) * delta:
        return base
    protected = sum(jobs[i][1] for i in order[: end + 1])
    if base.K < protected or capacity - base.K < x + y:
        return base
    moved = order[:pos] + (g,) + order[pos:end] + order[end + 1 :]
    trial = page.fixed(jobs, capacity, moved, delta)
    if preserve_head and trial.K != base.K:
        return base
    if trial.cost >= base.cost or trial.K < base.K or capacity - trial.K < x + y:
        return base
    old, new = (
        page.replay(jobs, capacity, p.order, p.keep, delta)[0] for p in (base, trial)
    )
    return trial if new < old else base


def decide(jobs, capacity, delta, *, preserve_head=False):
    jobs = tuple(jobs)
    plan = choose(jobs, capacity, delta, preserve_head=preserve_head)
    return Decision(plan.order, plan.keep, (0,) * len(jobs))
