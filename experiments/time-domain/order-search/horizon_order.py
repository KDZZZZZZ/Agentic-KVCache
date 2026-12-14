"""Finite-horizon selection on the accepted Dynasearch-1T path.

The first-read variant changes only the read queue, retaining the chosen
protection vector. Its queue must not be rescored to choose a new keep vector.
"""

import kv_order_search as search
from policies import Decision

SOURCES = (*search.SOURCES, "horizon_order.py")


def horizon(jobs, resident, delta):
    """First positive missing-job return or earliest possible page release."""
    events = []
    for (n, _, w, u), r in zip(jobs, resident):
        missing = n - r
        if missing and w > 0:
            events.append(w)
        release = max(w, missing * delta) + u
        if release > 0:
            events.append(release)
    return min(events, default=0)


def window_wait(jobs, starts, end):
    """Area under the waiting queue up to the common horizon."""
    return sum(max(0, min(t, end) - j[2]) for j, t in zip(jobs, starts))


def accepted_plans(jobs, capacity, delta):
    """Expose the v1 seed and strict improvements without changing its frozen sources."""
    search._validate(jobs, capacity, delta)
    order = search._clock_order(jobs, capacity, delta, memory=True)
    plan = search.page.fixed(jobs, capacity, order, delta)
    yield plan
    data = search._pack(jobs)
    for _ in range(3):
        if not plan.cost:
            return
        trial = search._search(jobs, capacity, delta, data, plan.order, 3, False).plan
        if trial.cost >= plan.cost:
            return
        yield trial
        plan = trial


def select(jobs, capacity, delta):
    """Keep search centers unchanged. Rank the finished plans by (window wait, F)."""
    jobs = tuple(jobs)
    plans = accepted_plans(jobs, capacity, delta)
    seed = next(plans)
    if not seed.cost:
        return seed
    end = horizon(jobs, (j[1] for j in jobs), delta)

    def score(plan):
        return window_wait(jobs, plan.starts, end), plan.cost

    return min((seed, *plans), key=score)


def first_read(jobs, capacity, delta, plan):
    """Move only the shortest eligible returned reader. Keep nonreaders in place."""
    keep = plan.keep
    missing = [j[0] - k for j, k in zip(jobs, keep)]
    queue = [i for i in plan.order if missing[i]]
    head = min(
        (i for i in queue if jobs[i][2] == 0), key=missing.__getitem__, default=None
    )
    if head is None or head == queue[0]:
        return plan.order

    # At t=0 fully retained requests with zero gap and hold release immediately.
    free = (
        capacity
        - sum(keep)
        + sum(
            n for i, (n, _, w, u) in enumerate(jobs) if not missing[i] and w == u == 0
        )
    )
    # After choosing retention, recompute the event horizon with the actual cut.
    end = horizon(jobs, keep, delta)
    if missing[head] > free or missing[head] * delta >= end:
        return plan.order

    # Stable tie breaking means no earlier returned job is as short. The head
    # finishes strictly inside the window, so this insertion strictly saves area.
    queue.remove(head)
    readers = iter([head, *queue])
    return tuple(next(readers) if missing[i] else i for i in plan.order)


def decide(jobs, capacity, delta, *, adjust_first=False):
    jobs = tuple(jobs)
    plan = select(jobs, capacity, delta)
    order = first_read(jobs, capacity, delta, plan) if adjust_first else plan.order
    return Decision(order, plan.keep, (0,) * len(jobs))
