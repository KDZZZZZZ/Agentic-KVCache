"""Exact zero-stall resource frontiers. Times are in nonnegative integer ticks."""
from fractions import Fraction
from math import inf

from page import fixed


def capacity_floor(jobs):
    return max(1, sum(r for _, r, _, _ in jobs), max((n for n, *_ in jobs), default=0))


def feasible(jobs, capacity, delta):
    if capacity < capacity_floor(jobs):
        raise ValueError("illegal initial state")
    order = sorted(range(len(jobs)), key=lambda i: jobs[i][2])
    return fixed(jobs, capacity, order, delta).cost == 0


def minimum_capacity(jobs, delta):
    lo = capacity_floor(jobs)
    hi = max(lo, sum(n for n, *_ in jobs))
    if not feasible(jobs, hi, delta):
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if feasible(jobs, mid, delta):
            hi = mid
        else:
            lo = mid + 1
    return lo


def maximum_page_time(jobs, capacity):
    """Largest positive delta with zero stall; None means no finite bandwidth.

    For a fixed initial retention and deadline-ordered reads each read constraint
    is c*delta <= deadline - slot_release, or c*delta <= deadline, with
    1 <= c <= total pages. All events at zero stall have integral times.
    The optimum over retention choices is again such a rational. Distinct
    candidates differ by at least 1/P**2, enabling exact reconstruction.
    """
    if capacity < capacity_floor(jobs):
        raise ValueError("illegal initial state")
    if all(n == r for n, r, _, _ in jobs):
        return inf
    if any(type(t) is not int for _, _, w, u in jobs for t in (w, u)):
        raise ValueError("normalize event times to integer ticks")
    pages = sum(n for n, *_ in jobs)
    lo = Fraction(1, pages)
    if not feasible(jobs, capacity, lo):
        return None
    hi = Fraction(max(w for _, _, w, _ in jobs) + 1)
    while (hi-lo)*4*pages**2 >= 1:
        mid = (lo+hi)/2
        if feasible(jobs, capacity, mid):
            lo = mid
        else:
            hi = mid
    return ((lo+hi)/2).limit_denominator(pages)
