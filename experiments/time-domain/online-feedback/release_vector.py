"""Move suffix protection without changing the ordered clock or total K."""

from fractions import Fraction
from heapq import heappop, heappush

from batch_cut import Decision, solve
from lazy_prefix import page


def redistribute(jobs, capacity, delta, base):
    """Prefer protecting returned jobs, then earlier releases, then earlier ranks.

    Each suffix job contributes a group of potentially evictable pages. The
    original starts impose nested upper bounds on cumulative exposed pages.
    On overflow protect the highest-priority pages still in the heap.
    """
    order = base.order
    h = next((p for p, i in enumerate(order) if jobs[i][0] > jobs[i][1]), None)
    if h is None or capacity <= max(job[0] for job in jobs):
        return base.keep
    size, hot, _, _ = jobs[order[h]]
    free = capacity - sum(job[1] for job in jobs)
    need = min(size - hot, 16) - free
    if need <= 0:
        return base.keep

    fixed = [
        p <= h or (jobs[i][0] == jobs[i][1] and jobs[i][2] == 0)
        for p, i in enumerate(order)
    ]
    budget = sum(jobs[i][1] - base.keep[i] for p, i in enumerate(order) if not fixed[p])
    if need > budget:
        return base.keep

    keep = list(base.keep)
    total = base.K
    slots = page._Slots(capacity, delta)
    heap: list[tuple[tuple[bool, int | Fraction, int], int, int]] = []
    missing = frozen = exposed = 0
    for p, i in enumerate(order):
        n, r, w, u = jobs[i]
        a = base.starts[i]
        missing += n - r
        if fixed[p]:
            frozen += r - keep[i]
        elif r:
            keep[i] = 0
            exposed += r
            heappush(heap, ((bool(w), a + u, p), i, r))

        # Before this release, all reads must fit both the lane and slot rank.
        limit = min(
            budget, min(a // delta, slots.by_time(a) - total) - missing - frozen
        )
        while exposed > limit:
            key, j, count = heappop(heap)
            protected = min(count, exposed - limit)
            keep[j] += protected
            exposed -= protected
            if count > protected:
                heappush(heap, (key, j, count - protected))
        slots.add(a + u, n)
    assert exposed == budget
    return tuple(keep)


def decide(jobs, capacity, delta):
    jobs = tuple(jobs)
    base = solve(jobs, capacity, delta)
    keep = redistribute(jobs, capacity, delta, base)
    return Decision(base.order, keep, (0,) * len(jobs))
