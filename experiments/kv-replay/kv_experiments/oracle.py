"""Exhaustive independent small-instance oracle for page-at-a-time scheduling.

A job is (n_pages, initial_hot_pages, tool_return_tick, use_duration_ticks).
A read takes delta ticks and reserves one slot at its start. All pages are
private. Concurrent use occupies the whole job until its release. The only
evictions are free suffix trims chosen at tick zero. Integer times only.
"""

from functools import lru_cache
from itertools import product
from math import inf


def oracle(jobs, M, order=None, delta=1):
    """Return the minimum total extra wait. Optional order fixes *use starts*.

    Try every initial retention vector, then every possible next page, even
    those that interleave different requests. No assumed read order or
    structural pruning based on a particular scheduler. Only for small N, M.

    It suffices to start an eligible use immediately since this can only free
    its slots sooner. With an imposed order, start the longest eligible prefix
    of the remaining order. If we idle, the next decision need only be made
    when some in-use pages are released or a fully loaded job's tool returns.
    A read following a shorter idle can be moved ahead of the idle without
    blocking any other read or delaying any use. While the channel is busy,
    fully loaded jobs can still start use and release their slots. A state
    without any feasible move or future event is a dead end.
    """
    jobs = tuple(tuple(job) for job in jobs)
    if type(M) is not int or M <= 0:
        raise ValueError("M must be a positive integer")
    if type(delta) is not int or delta <= 0:
        raise ValueError("delta must be a positive integer")
    for job in jobs:
        if len(job) != 4 or any(type(v) is not int for v in job):
            raise ValueError("expected integer (n, r, w, u)")
        n, r, w, u = job
        if not (1 <= n <= M and 0 <= r <= n and min(w, u) >= 0):
            raise ValueError("invalid job")
    if sum(job[1] for job in jobs) > M:
        raise ValueError("initial hot pages exceed capacity")
    ids = tuple(range(len(jobs)))
    priority = ids if order is None else tuple(order)
    if sorted(priority) != list(ids):
        raise ValueError("order must permute the zero-based job indices")
    if not jobs:
        return 0
    sizes, hot, waits, uses = zip(*jobs)

    # For job i, x[i] >= 0 is its loaded page count before use. Negative
    # values encode active or finished jobs as -1 - remaining_use_ticks.
    @lru_cache(None)
    def solve(t, x, reading=-1, remaining=0):
        x = list(x)
        cost = 0
        for i in priority:
            if x[i] < 0:
                continue
            if x[i] == sizes[i] and t >= waits[i]:
                x[i] = -1 - uses[i]
                cost += t - waits[i]
            elif order is not None:
                break
        if all(v < 0 for v in x):
            return cost

        def advance(dt):
            return tuple(min(-1, v + dt) if v < 0 else v for v in x)

        dt = inf
        for i, v in enumerate(x):
            if v < -1:
                dt = min(dt, -1 - v)
            elif v == sizes[i] and waits[i] > t:
                dt = min(dt, waits[i] - t)

        if remaining:
            # The reserved slot cannot be reused during the read. No other
            # read can start, so capacity is checked only at dispatch.
            if dt < remaining:
                return cost + solve(t + dt, advance(dt), reading, remaining - dt)
            after = list(advance(remaining))
            after[reading] += 1
            return cost + solve(t + remaining, tuple(after))

        occupied = sum(v if v >= 0 else (sizes[i] if v < -1 else 0)
                       for i, v in enumerate(x))
        best = inf
        if occupied < M:
            after = list(advance(min(dt, delta)))
            for i in ids:
                if 0 <= x[i] < sizes[i]:
                    if dt < delta:
                        best = min(best, solve(t + dt, tuple(after), i, delta - dt))
                    else:
                        after[i] += 1
                        best = min(best, solve(t + delta, tuple(after)))
                        after[i] -= 1

        if dt != inf:
            best = min(best, solve(t + dt, advance(dt)))
        return cost + best

    answer = min(solve(0, x) for x in product(*(range(r + 1) for r in hot)))
    solve.cache_clear()
    return answer
