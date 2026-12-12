"""Two endpoints for fixed last-read order with independent recovery times."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from time_solver import Time, page  # noqa: E402


@dataclass(frozen=True)
class ReadPlan:
    order: tuple[int, ...]  # readers only
    keep: tuple[int, ...]
    starts: tuple[Time, ...]
    cost: Time
    L: int  # retention endpoints exclude the fully retained set
    U: int


def fixed_read(jobs, capacity, readers, delta=1):
    """Minimize wait for this exact sequence of last reads.

    Omitted requests must be fully hot and stay resident until use. Each listed
    request must read at least one page. A read can finish before tool return.
    """
    jobs, readers = tuple(jobs), tuple(readers)
    page._check(jobs, capacity, delta)
    ids = set(range(len(jobs)))
    if any(type(i) is not int or i not in ids for i in readers) or len(
        set(readers)
    ) != len(readers):
        raise ValueError("Expected distinct valid reader indices")
    held = ids.difference(readers)
    if any(jobs[i][0] != jobs[i][1] for i in held):
        raise ValueError("Only a fully hot request may skip reading")
    reserved = sum(jobs[i][0] for i in held)
    slots = capacity - reserved
    caps = [min(jobs[i][0] - 1, jobs[i][1]) for i in readers]

    def calendar():
        lane = page._Slots(slots, delta)
        for i in held:
            size, _, due, hold = jobs[i]
            lane.add(due + hold, size)
        return lane

    # Only the completion of the last read is ordered. Starts can decrease.
    rank = calendar()
    starts = [job[2] for job in jobs]
    pages = hot = low = 0
    for i, cap in zip(readers, caps):
        size, _, due, hold = jobs[i]
        pages += size
        hot += cap
        start = max(due, (pages - hot) * delta, rank.by_rank(pages))
        starts[i] = start
        low = max(low, pages - start // delta)
        rank.add(start + hold, size)

    # All previous reads must finish by every following start. These suffix
    # minima make the inverse capacity scan monotone even across overtakes.
    deadlines = [starts[i] for i in readers]
    for k in range(len(readers) - 2, -1, -1):
        deadlines[k] = min(deadlines[k], deadlines[k + 1])
    time = calendar()
    high = hot
    pages = hot = 0
    for i, cap, deadline in zip(readers, caps, deadlines):
        size, _, _, hold = jobs[i]
        pages += size
        hot += cap
        high = min(high, hot + time.by_time(deadline) - pages)
        time.add(starts[i] + hold, size)
    if high < 0 or low > high + 1:
        raise ArithmeticError("Invalid last-read endpoints")

    def at(kept):
        remaining = kept
        keep = [j[0] for j in jobs]
        for i, cap in zip(readers, caps):
            keep[i] = min(remaining, cap)
            remaining -= keep[i]
        if low <= high:
            cost = sum(starts[i] - jobs[i][2] for i in readers)
            return ReadPlan(readers, tuple(keep), tuple(starts), cost, low, high)
        # A physical plan at the upper of two crossing totals can deadlock.
        lane = calendar()
        actual = starts.copy()
        demand = kept
        for i in readers:
            size, _, due, hold = jobs[i]
            demand += size - keep[i]
            start = max(due, (demand - kept) * delta, lane.by_rank(demand))
            if start == float("inf"):
                return None
            actual[i] = start
            lane.add(start + hold, size)
        cost = sum(actual[i] - jobs[i][2] for i in readers)
        return ReadPlan(readers, tuple(keep), tuple(actual), cost, low, high)

    first = at(high)
    if first is None:
        raise ArithmeticError("Lower-total endpoint should be feasible")
    if low <= high:
        return first
    other = at(low)
    return other if other is not None and other.cost <= first.cost else first


def project(jobs, capacity, delta, seed):
    """Optimize last-read order inherited from a feasible ordered plan, then lift."""
    if not seed.cost:
        return seed
    readers = tuple(i for i in seed.order if seed.keep[i] < jobs[i][0])
    read = fixed_read(jobs, capacity, readers, delta)
    if read.cost > seed.cost:
        raise ArithmeticError("Lost the original read schedule")
    order = tuple(sorted(seed.order, key=read.starts.__getitem__))
    if order == seed.order:
        return seed
    plan = page.fixed(jobs, capacity, order, delta)
    if plan.cost > read.cost:
        raise ArithmeticError("Recovery-order projection failed")
    return plan if plan.cost < seed.cost else seed
