"""Independent time-domain suffix bounds for the frozen private-page planner.

The time-domain variants preserve PrefixEvaluator's nominations and ties.
The return-guided variants additionally nominate the earliest tool return.
The suffix bounds are in waiting units, not sums of absolute start times.
"""

from __future__ import annotations

import sys
from copy import copy
from heapq import merge
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "prefix-study"))
from prefix_solver import PrefixEvaluator, Time, _RankScan, page, solve_with_prefixes  # noqa: E402


VARIANTS = {
    "Ours": ("old", 1),
    "Old-2": ("old", 2),
    "Fusion": ("fusion", 1),
    "Time-Linear": ("linear", 1),
    "Time-Full": ("full", 1),
    "Linear-2": ("linear", 2),
    "Full-2": ("full", 2),
}
EVENT_METHODS = tuple(VARIANTS)
RETURN_METHODS = ("Return-2", "Return-Roll", "Return-Guide")
METHODS = EVENT_METHODS + RETURN_METHODS


def _max_order(values, streams):
    """Sort pointwise maxima by assigning each index to one attaining stream."""
    unseen = set(values)
    parts = []
    for order, key in streams:
        part = []
        for i in order:
            if i in unseen and key(i) == values[i]:
                part.append(i)
                unseen.remove(i)
        parts.append(part)
    if unseen:
        raise AssertionError("Missing a component of the maximum")
    return list(merge(*parts, key=values.__getitem__))


class TimeEvaluator(PrefixEvaluator):
    """A prefix state with shared immutable indices and isolated trial children."""

    def __init__(self, jobs, capacity, delta=1):
        super().__init__(jobs, capacity, delta)
        ids = range(len(self.jobs))
        jobs = self.jobs
        self.indices = page._indices(jobs, delta)
        self.by_due = sorted(ids, key=lambda i: jobs[i][2])
        self.by_due_use = sorted(ids, key=lambda i: jobs[i][2] + jobs[i][3])
        self.read_use = [(n - r) * delta + u for n, r, _, u in jobs]
        self.by_read_use = sorted(ids, key=self.read_use.__getitem__)

    def child(self, i):
        # PrefixEvaluator.commit replaces tracks (copy-on-append). Only the
        # pending mask is mutated in place. All sort indices are read-only.
        other = copy(self)
        other._pending = self._pending.copy()
        other.commit(i)
        return other

    def _releases(self, kind, v, by_v, by_use):
        jobs = self.jobs
        if kind == "full":
            ell = {i: v[i] + jobs[i][3] for i in v}
            return [(ell[i], jobs[i][0]) for i in sorted(v, key=ell.__getitem__)]

        # Linear version, attachment §5.1. Floor by rho *after* merging:
        # applying a common floor preserves the order.
        rho = min(v[i] + jobs[i][3] for i in v)
        u_min = jobs[by_use[0]][3]
        t = self._optimistic.last
        offset = (self.pages - self.resident) * self.delta
        streams = (
            (by_v, lambda i: v[i] + u_min),
            (by_use, lambda i: t + jobs[i][3]),
            (self.by_due_use, lambda i: jobs[i][2] + jobs[i][3]),
            (self.by_read_use, lambda i: offset + self.read_use[i]),
        )
        relaxed = {i: max(key(i) for _, key in streams) for i in v}
        order = _max_order(relaxed, streams)
        return [(max(rho, relaxed[i]), jobs[i][0]) for i in order]

    def lower_bound(self, kind):
        """Lower bound on remaining wait given the already committed prefix."""
        if kind not in ("old", "fusion", "linear", "full"):
            raise ValueError(kind)
        jobs, d, m = self.jobs, self.delta, self.capacity
        state = self._optimistic_state()
        pages, resident, t, events = state
        solo, sizes, missing, by_solo, uses, ends = self.indices
        v, slots = {}, {}
        for i, start, _, space in page._candidates(jobs, self._pending, sizes, m, d, state):
            v[i] = start
            slots[i] = space
        if not v:
            return 0
        due_sum = sum(jobs[i][2] for i in v)
        if kind == "old":
            rank = page._batch_bound(jobs, self._pending, m, d, state, self.indices)
            return max(sum(v.values()), rank) - due_sum

        def active(order):
            return [i for i in order if self._pending[i]]

        s, q, us = map(active, (sizes, missing, uses))
        offset = pages - resident
        by_v = _max_order(
            v,
            (
                (s, lambda i: max(t, slots[i])),
                (self.by_due, lambda i: jobs[i][2]),
                (q, lambda i: (offset + jobs[i][0] - jobs[i][1]) * d),
            ),
        )
        if kind == "fusion":
            # Pointwise max with the *unchanged* original rank curve.
            es, fs = active(by_solo), active(ends)
        else:
            releases = self._releases(kind, v, by_v, us)
            supply = list(merge(events, releases, key=lambda event: event[0]))
            identity = _RankScan(supply, m, d)

        # Merge the optimistic prefix and the recursively generated virtual
        # groups. Only earlier ranks supply slots to the current rank.
        virtual: list[tuple[Time, int]] = []
        head = tail = h = total = 0
        z = m
        budget = offset
        for k, i in enumerate(s):
            pages += jobs[i][0]
            budget += jobs[q[k]][0] - jobs[q[k]][1]
            while z < pages:
                if head < len(events) and (tail == len(virtual) or events[head][0] <= virtual[tail][0]):
                    release, count = events[head]
                    head += 1
                else:
                    release, count = virtual[tail]
                    tail += 1
                z += count
                h = max(h, release) + count * d
            rank_time = max(0, h - (z - pages) * d)
            if kind == "fusion":
                start = max(t, solo[es[k]], budget * d, rank_time)
                end = solo[fs[k]] + jobs[fs[k]][3]
                total += max(start, v[by_v[k]])
            else:
                start = max(v[by_v[k]], budget * d, rank_time, identity.at(pages))
                end = releases[k][0]
                total += start
            if k == 0:
                first = start
            g = max(start + jobs[us[0]][3], first + jobs[us[k]][3], end)
            virtual.append((g, jobs[s[-1 - k]][0]))
        return total - due_sum

    def nominations(self):
        """Original ready and release proposals, sorted by the original tie key."""
        candidates = self.evaluate()

        def key(i):
            n, _, w, u = self.jobs[i]
            c = candidates[i]
            return c.earliest, c.earliest + u, c.resource_ready, w, n, i

        first = min(candidates, key=key)
        release = min(candidates, key=lambda i: (candidates[i].earliest + self.jobs[i][3], key(i)))
        return (first,) if first == release else (first, release)

    def value(self, kind, depth):
        """F(prefix) + remaining estimate. Only depth zero is a certified bound."""
        if depth == 0 or not any(self._pending):
            return self.cost + self.lower_bound(kind)
        return min(self.child(i).value(kind, depth - 1) for i in self.nominations())

    def choose(self, kind, depth):
        if depth < 1:
            raise ValueError("Positive lookahead depth required")
        choices = self.nominations()
        if len(choices) == 1:
            return choices[0]
        return min(choices, key=lambda i: self.child(i).value(kind, depth - 1))


def solve_time(jobs, capacity, delta=1, *, kind="full", depth=1):
    """Recede one decision at a time, preserving the original zero-cost exit."""
    if kind not in ("old", "fusion", "linear", "full") or type(depth) is not int or depth < 1:
        raise ValueError("Unknown bound or invalid lookahead depth")
    jobs = tuple(jobs)
    by_return = sorted(range(len(jobs)), key=lambda i: jobs[i][2])
    plan = page.fixed(jobs, capacity, by_return, delta)
    if plan.cost == 0:
        return plan
    state = TimeEvaluator(jobs, capacity, delta)
    order = []
    for _ in jobs:
        chosen = state.choose(kind, depth)
        state.commit(chosen)
        order.append(chosen)
    return page.fixed(jobs, capacity, order, delta)


class ReturnEvaluator(TimeEvaluator):
    """Full-2 proposals plus the first pending job in stable tool-return order."""

    def nominations(self):
        events = super().nominations()
        due = next(i for i in self.by_due if self._pending[i])
        return events if due in events else (*events, due)


def solve_return(jobs, capacity, delta=1, *, method="Return-Guide"):
    """Compare two-step prefixes and optionally complete them by tool return.

    Return-2 follows time-domain scores alone. Return-Roll follows feasible
    completion costs, breaking ties by time-domain score. Return-Guide keeps
    the Return-2 search path and the best complete plan seen along it.
    """
    if method not in RETURN_METHODS:
        raise ValueError(method)
    jobs = tuple(jobs)
    due = sorted(range(len(jobs)), key=lambda i: jobs[i][2])
    incumbent = page.fixed(jobs, capacity, due, delta)
    if incumbent.cost == 0:
        return incumbent
    state = ReturnEvaluator(jobs, capacity, delta)
    prefix: list[int] = []

    def score(leaf, moves):
        nonlocal incumbent
        bound = leaf.cost + leaf.lower_bound("full")
        # Only a leaf bound can exclude an improvement over the incumbent.
        # Keep searching the same path even if its completion is skipped.
        if method == "Return-Roll" or (method == "Return-Guide" and bound < incumbent.cost):
            order = [*prefix, *moves, *(i for i in due if leaf._pending[i])]
            candidate = page.fixed(jobs, capacity, order, delta)
            if candidate.cost < incumbent.cost:
                incumbent = candidate
            if method == "Return-Roll":
                return candidate.cost, bound
        return bound, 0

    def two_steps(i):
        child = state.child(i)
        return min(score(child.child(j), (i, j)) for j in child.nominations())

    for _ in jobs:
        choices = state.nominations()
        # With one first move, all its continuations are also explored at
        # the next step, including the same earliest-return completion.
        i = choices[0] if len(choices) == 1 else min(choices, key=two_steps)
        state.commit(i)
        prefix.append(i)
    chosen = page.fixed(jobs, capacity, prefix, delta)
    if method == "Return-Guide" and incumbent.cost < chosen.cost:
        return incumbent
    return chosen


def solve_method(name, jobs, capacity, delta=1):
    if name == "Ours":
        return solve_with_prefixes(jobs, capacity, delta)
    if name in RETURN_METHODS:
        return solve_return(jobs, capacity, delta, method=name)
    kind, depth = VARIANTS[name]
    return solve_time(jobs, capacity, delta, kind=kind, depth=depth)
