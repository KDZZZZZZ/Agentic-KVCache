"""Exact acceleration of the existing guarded prefix rule by nominated endpoints."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "prefix-study"))
from prefix_solver import PrefixEvaluator, page  # noqa: E402


def _finish(jobs, capacity, delta, order):
    # Rebuild once, only when a nominated optimistic time cannot be certified.
    exact = PrefixEvaluator(jobs, capacity, delta)
    for i in order:
        exact.commit(i)
    while len(order) < len(jobs):
        i = exact.choose_next(exact.evaluate())
        exact.commit(i)
        order.append(i)
    return tuple(order)


def choose_order(jobs, capacity, delta):
    order: list[int] = []
    remaining = [True] * len(jobs)
    indices = page._indices(jobs, delta)
    calendar = page._Slots(capacity, delta)
    low, ceiling = 0, capacity
    state: tuple = (0, 0, 0, [])
    while len(order) < len(jobs):
        first = release = None
        for i, t, lane, slots in page._candidates(
            jobs, remaining, indices[1], capacity, delta, state
        ):
            size, _, due, use = jobs[i]
            key = (t, t + use, max(lane, slots), due, size, i)
            if first is None or key < first:
                first = key
            if release is None or (key[1], key) < (release[1], release):
                release = key

        assert first is not None and release is not None
        nominees = (first,) if first == release else (first, release)
        if low > ceiling or any(
            state[0] + key[4] - key[0] // delta > ceiling for key in nominees
        ):
            return _finish(jobs, capacity, delta, order)

        def score(key):
            t, i = key[0], key[-1]
            after = page._next(jobs, state, i, t)
            remaining[i] = False
            singles = sum(
                v
                for _, v, _, _ in page._candidates(
                    jobs, remaining, indices[1], capacity, delta, after
                )
            )
            rank = page._batch_bound(jobs, remaining, capacity, delta, after, indices)
            remaining[i] = True
            # The optimistic prefix cost is shared by both certified nominees.
            return t + max(singles, rank), key

        winner = first if first == release else min(nominees, key=score)
        t, i = winner[0], winner[-1]
        remaining[i] = False
        order.append(i)
        state = page._next(jobs, state, i, t)
        pages, hot = state[:2]
        low = max(low, pages - t // delta)
        ceiling = min(ceiling, hot + calendar.by_time(t) - pages)
        calendar.add(t + jobs[i][3], jobs[i][0])
    return tuple(order)


def solve(jobs, capacity, delta=1):
    """Same plan and positive-cost tie rule as prefix_solver.solve_with_prefixes."""
    jobs = tuple(jobs)
    due = sorted(range(len(jobs)), key=lambda i: jobs[i][2])
    first = page.fixed(jobs, capacity, due, delta)
    if first.cost == 0:
        return first
    plan = page.fixed(jobs, capacity, choose_order(jobs, capacity, delta), delta)
    return first if first.cost < plan.cost else plan
