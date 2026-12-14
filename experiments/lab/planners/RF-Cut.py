"""RF-Cut v1. A rolling first-read frontier and a certified retention cut.

Preserve Rank-Frontier on its original page domain. For larger reads the
admission test uses only the current estimated hold and the physical miss.
"""

from heapq import heappop, heappush
from pathlib import Path
from runpy import run_path

_parent = run_path(str(Path(__file__).with_name("Rank-Frontier.py")))
rank = _parent["rank_first"]
page = rank.lazy_prefix.page
DEPENDENCIES = ("Rank-Frontier.py", *rank.SOURCES)


def rolling_order(jobs, delta):
    """Reapply the earliest solo recovery rule in a virtual serial queue."""
    future: list[tuple] = []
    hot: list[tuple] = []
    for i, (n, r, w, _) in enumerate(jobs):
        (future if n > r else hot).append((w, i))
    future.sort(reverse=True)
    hot.sort(reverse=True)
    queue: list[tuple[int, int, int]] = []
    order = []
    clock = 0
    while future or queue:
        # Unseen requests with w beyond the current minimum cannot win.
        while future:
            if queue:
                miss, _, h = queue[0]
                if future[-1][0] > max(jobs[h][2], clock + miss * delta):
                    break
            _, i = future.pop()
            n, r, _, _ = jobs[i]
            heappush(queue, (n - r, n, i))
        miss, _, h = heappop(queue)
        clock = max(jobs[h][2], clock + miss * delta)
        # These warm jobs can return during this read. Put them ahead of the
        # reader so the executor's predecessor rule protects their hot pages.
        while hot and hot[-1][0] <= clock:
            order.append(hot.pop()[1])
        order.append(h)
    order.extend(i for _, i in reversed(hot))
    return tuple(order)


def choose(jobs, capacity, delta):
    """Return the decision and branch, without keeping cross-call state."""
    jobs = tuple(jobs)
    if all(n - r <= rank.BATCH for n, r, _, _ in jobs):
        return _parent["decide"](jobs, capacity, delta), "original"
    page._check(jobs, capacity, delta)
    # Empirical admission rule, not a guarantee about future arrivals.
    branch = "hold_guard"
    if any((n - r) * delta > u for n, r, _, u in jobs):
        order = rolling_order(jobs, delta)
        pos = next(k for k, i in enumerate(order) if jobs[i][0] > jobs[i][1])
        charged = sum(jobs[i][1] for i in order[: pos + 1])
        n, r, _, _ = jobs[order[pos]]
        missing = n - r
        branch = "slot_guard"
        if charged + missing <= capacity:
            plan = page.fixed(jobs, capacity, order, delta)
            # Protect the entire leading hot prefix, including the reader's
            # own prefix. Leave enough unprotected space for a whole read.
            if charged <= plan.K <= capacity - missing:
                return rank.Decision(order, plan.keep, (0,) * len(jobs)), "rolling"
    plan = rank.lazy_prefix.solve(jobs, capacity, delta)
    return rank.Decision(plan.order, plan.keep, (0,) * len(jobs)), branch


def decide(jobs, capacity, delta):
    return choose(jobs, capacity, delta)[0]
