"""Exact feasibility at *prescribed* recovery times on the private-page model.

Each job is (pages, hot_prefix, return_time, hold_time). A job may remain
ready until its specified start. Reads are serial, reserve a slot at dispatch,
and take delta each. Only initial hot suffixes may be trimmed. All times use
integers or fractions. Both sweeps take O(N log N) time and O(N) space.
"""

from fractions import Fraction
from itertools import groupby
from pathlib import Path
import sys

ARCHIVE = Path(__file__).resolve().parents[1] / "kv-replay" / "kv_experiments"
if str(ARCHIVE) not in sys.path:
    sys.path.insert(0, str(ARCHIVE))
import page  # noqa: E402 - the archived solver lives outside this directory.


def _starts(jobs, starts):
    starts = tuple(starts)
    if len(starts) != len(jobs) or any(not isinstance(t, (int, Fraction)) or t < 0 for t in starts):
        raise ValueError("expected one nonnegative exact start per job")
    return starts


def feasible_retention(jobs, capacity, starts, delta=1):
    """All feasible initial retained-page totals K as an inclusive integer interval.

    The result is a Python range, empty for an infeasible timetable. For any
    K in this range, keep the first K hot pages in nondecreasing start order.

    Z(t) counts the M initial virtual slots plus the number of reusable slots
    that could each finish one serial read by t. A group of n slots released
    at f costs n*delta after max(f, previous finish). The initial M slots
    still need the independent bandwidth check for actual missing pages.
    """
    jobs = tuple(jobs)
    page._check(jobs, capacity, delta)
    starts = _starts(jobs, starts)
    lower, upper = 0, sum(job[1] for job in jobs)
    required = resident = 0
    slots = page._Slots(capacity, delta)
    order = sorted(range(len(jobs)), key=starts.__getitem__)
    for t, group in groupby(order, key=starts.__getitem__):
        # Read Z before adding this group. Even a zero-duration use cannot
        # release a slot early enough to complete another read at this t.
        z = slots.by_time(t)
        for i in group:
            size, hot, due, hold = jobs[i]
            if t < due:
                return range(0)
            required += size
            resident += hot
            slots.add(t + hold, size)
        budget = t // delta
        if required - resident > budget or required > z:
            return range(0)
        lower = max(lower, required - budget)
        upper = min(upper, resident + z - required)
        if lower > upper:
            return range(0)
    return range(lower, upper + 1)


def waiting_area(jobs, starts):
    """Integrate the waiting count over sorted return and start events."""
    jobs = tuple(jobs)
    starts = _starts(jobs, starts)
    changes: dict[int | Fraction, int] = {}
    for (_, _, due, _), t in zip(jobs, starts):
        if not isinstance(due, (int, Fraction)) or not 0 <= due <= t:
            raise ValueError("each return must occur between zero and its start")
        changes[due] = changes.get(due, 0) + 1
        changes[t] = changes.get(t, 0) - 1
    area = previous = waiting = 0
    for t in sorted(changes):
        area += (t - previous) * waiting
        waiting += changes[t]
        previous = t
    return area
