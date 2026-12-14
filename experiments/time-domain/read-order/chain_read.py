"""Bound whole recovery chains, then free the recovery order at fixed read order."""

import sys
from bisect import bisect_left
from heapq import nlargest
from itertools import accumulate

from read_order import HERE, page, project

sys.path.insert(0, str(HERE.parent / "certified"))
from relocate import improve  # noqa: E402
from time_solver import solve_with_prefixes  # noqa: E402


def gap(left, right, capacity, delta):
    """Exact spacing for two consecutive uses starting with a free warm pool."""
    excess = left[0] + right[0] - capacity
    return left[3] + excess * delta if excess > 0 else 0


def chain_tails(rest, job, capacity, delta, early, later):
    """Sum the least suffix starts satisfying every adjacent capacity constraint."""
    m = len(rest)
    tails = [0] * (m + 1)
    if not m:
        return tails
    offset = list(
        accumulate(
            (gap(a, b, capacity, delta) for a, b in zip(rest, rest[1:])), initial=0
        )
    )
    # For a suffix starting at k, records are the strict running maxima of
    # later[h] - offset[h]. Store them rightmost first, hence in descending value.
    indices: list[int] = []
    negatives: list = []
    area = [0] * (m + 1)
    total = 0
    for k in range(m - 1, -1, -1):
        total += offset[k]
        value = later[k] - offset[k]
        while negatives and negatives[-1] >= -value:
            negatives.pop()
            indices.pop()
        end = indices[-1] if indices else m
        area[k] = (end - k) * value + area[end]
        indices.append(k)
        negatives.append(-value)
        start = early[k] + gap(job, rest[k], capacity, delta) - offset[k]
        p = bisect_left(negatives, -start)
        end = indices[p - 1] if p else m
        tails[k] = total + (end - k) * start + area[end]
    return tails


def bounds(jobs, capacity, delta, order, j):
    """Yield old and chain lower bounds for inserting j at each residual cut."""
    job = jobs[j]
    n, r, w, _ = job
    rest = [jobs[i] for i in order if i != j]
    # The residual schedule omits j. Its releases upper-bound available slots.
    residual = page._Slots(capacity, delta)
    absent = page._Slots(capacity, delta)
    present = page._Slots(capacity, delta)
    present.add(max(w, (n - r) * delta) + job[3], n)
    b, demand, missing, conflict = [0], [0], [0], [0]
    for item in rest:
        size, hot, due, hold = item
        demand.append(demand[-1] + size)
        missing.append(missing[-1] + size - hot)
        t = max(b[-1], due, missing[-1] * delta, residual.by_rank(demand[-1]))
        b.append(t)
        conflict.append(max(conflict[-1], t + gap(item, job, capacity, delta)))
        for clock in (residual, absent, present):
            clock.add(t + hold, size)

    old, early, later = [], [], []
    for h, t in enumerate(b):
        lane = (missing[h] + n - r) * delta
        rank = demand[h] + n
        old.append(max(t, w, lane, absent.by_rank(rank)))
        early.append(max(old[-1], conflict[h]))
        if h:
            later.append(max(t, lane, present.by_rank(rank)))
    sums = list(accumulate(later, initial=0))
    tails = chain_tails(rest, job, capacity, delta, early, later)
    prefix = -sum(item[2] for item in jobs)
    for k, t in enumerate(old):
        prefix += b[k]
        end = bisect_left(later, t, lo=k)
        original = prefix + (1 + end - k) * t + sums[-1] - sums[end]
        yield original, prefix + early[k] + tails[k]


def relocate(jobs, capacity, delta, seed, *, guard=True):
    """Try the best chain nomination and optionally the previous one, once each."""
    if not seed.cost:
        return seed
    # All pairwise spacings vanish, so both rankings are identical.
    if sum(nlargest(2, (j[0] for j in jobs))) <= capacity:
        return improve(jobs, capacity, delta, seed, limit=1)[0]
    old = new = (seed.cost, 0, 0, 0)
    for pos, j in enumerate(seed.order):
        for k, (original, bound) in enumerate(
            bounds(jobs, capacity, delta, seed.order, j)
        ):
            if k != pos and k != pos + 1:
                distance = abs(k - pos)
                old = min(old, (original, distance, pos, k))
                new = min(new, (bound, distance, pos, k))
    best = seed
    for bound, _, pos, k in [old, new] if guard and old[2:] != new[2:] else [new]:
        if bound >= best.cost:
            continue
        order = list(seed.order)
        order.insert(k, order.pop(pos))
        candidate = page.fixed(jobs, capacity, order, delta)
        if candidate.cost < best.cost:
            best = candidate
    return best


def solve(jobs, capacity, delta=1):
    jobs = tuple(jobs)
    plan = solve_with_prefixes(jobs, capacity, delta)
    if not plan.cost:
        return plan
    plan = relocate(jobs, capacity, delta, plan)
    for _ in range(2):
        other = project(jobs, capacity, delta, plan)
        if other.cost == plan.cost:
            break
        plan = other
    return plan
