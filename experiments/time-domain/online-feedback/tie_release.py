"""Select among returned requests with the same physical read duration."""

from batch_cut import Decision, solve
from lazy_prefix import page


def choose(jobs, capacity, delta):
    base = solve(jobs, capacity, delta)
    missing = [n - r for n, r, _, _ in jobs]
    h = next((i for i in base.order if missing[i]), None)
    if h is None or jobs[h][2]:
        return base
    peers = (i for i in base.order if missing[i] == missing[h] and jobs[i][2] == 0)
    # Stable tie: keep the current head when it already has the most pages.
    candidate = max(peers, key=lambda i: jobs[i][0])
    if candidate == h:
        return base
    order = list(base.order)
    order.remove(candidate)
    order.insert(order.index(h), candidate)
    trial = page.fixed(jobs, capacity, order, delta)
    if trial.cost > base.cost or trial.K < base.K:
        return base
    return trial


def decide(jobs, capacity, delta):
    jobs = tuple(jobs)
    plan = choose(jobs, capacity, delta)
    return Decision(plan.order, plan.keep, (0,) * len(jobs))
