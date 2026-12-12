"""Screen every single-request relocation using two relaxed recovery timelines."""

from bisect import bisect_left
from heapq import heapify, heappop
from itertools import accumulate
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from time_solver import page  # noqa: E402


def insertion_bounds(jobs, capacity, delta, order, j):
    """Lower bound on F for each insertion of j into the order without j."""
    n, r, w, u = jobs[j]
    rest = tuple(i for i in order if i != j)
    # b[h] is the optimistic start at rank h after removing j (b[0] = 0).
    b, demand, reads = [0], [0], [0]
    base = page._Slots(capacity, delta)
    absent = page._Slots(capacity, delta)
    present = page._Slots(capacity, delta)
    present.add(max(w, (n - r) * delta) + u, n)
    for i in rest:
        size, hot, due, hold = jobs[i]
        demand.append(demand[-1] + size)
        reads.append(reads[-1] + size - hot)
        t = max(b[-1], due, reads[-1] * delta, base.by_rank(demand[-1]))
        b.append(t)
        for slots in (base, absent, present):
            slots.add(t + hold, size)

    # Supply includes *all* optimistic releases, including future jobs.
    # This is a relaxation. Both rank cursors can now advance monotonically.
    early, later = [], []
    for h, t in enumerate(b):
        lane = (reads[h] + n - r) * delta
        rank = demand[h] + n
        early.append(max(t, w, lane, absent.by_rank(rank)))
        if h:
            later.append(max(t, lane, present.by_rank(rank)))
    prefix = list(accumulate(b))
    sums = list(accumulate(later, initial=0))
    due_sum = sum(job[2] for job in jobs)
    for k, t in enumerate(early):
        split = bisect_left(later, t, lo=k)
        tail = (split - k) * t + sums[-1] - sums[split]
        yield prefix[k] + t + tail - due_sum


def improve(jobs, capacity, delta, seed, *, limit=None):
    """Return (plan, number of exact trials). Uncapped gives the best relocation.

    One fixed reference per pass. Adjacent transpositions have two generators.
    Keep only the leftward one. On ties retain the seed.
    """
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError("Expected a nonnegative trial limit or None")
    if not seed.cost or limit == 0:
        return seed, 0
    queue: list[tuple] = []
    for pos, j in enumerate(seed.order):
        for k, lower in enumerate(
            insertion_bounds(jobs, capacity, delta, seed.order, j)
        ):
            if k != pos and k != pos + 1 and lower < seed.cost:
                item = (lower, abs(k - pos), pos, k)
                if limit == 1 and queue:
                    queue[0] = min(queue[0], item)
                else:
                    queue.append(item)
    heapify(queue)
    best = seed
    trials = 0
    while queue and queue[0][0] < best.cost and (limit is None or trials < limit):
        _, _, pos, k = heappop(queue)
        order = list(seed.order)
        order.insert(k, order.pop(pos))
        candidate = page.fixed(jobs, capacity, order, delta)
        trials += 1
        if candidate.cost < best.cost:
            best = candidate
    return best, trials


def descend(jobs, capacity, delta, seed):
    """Repeat exact passes until no strict single-request move improves F."""
    passes = trials = 0
    while seed.cost:
        plan, tested = improve(jobs, capacity, delta, seed)
        passes += 1
        trials += tested
        if plan.cost == seed.cost:
            break
        seed = plan
    return seed, passes, trials
