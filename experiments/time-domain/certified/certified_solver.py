"""Certified free-order search, using only one deterministic private-page snapshot."""

from __future__ import annotations

import sys
from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction
from heapq import heappop, heappush
from itertools import accumulate, count
from pathlib import Path

from relocate import descend

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from time_solver import Time, TimeEvaluator, page, solve_with_prefixes  # noqa: E402


@dataclass(frozen=True)
class Result:
    plan: page.Plan
    lower: Time
    expanded: int
    regions: int
    dominated: int

    @property
    def optimal(self) -> bool:
        return self.plan.cost == self.lower


@dataclass(frozen=True)
class _Region:
    target: int | None
    deadline: Time
    offset: Time
    after: frozenset[int]


def _regions(root, baseline):
    """Partition strict improvements by first beneficiary in a fixed priority list.

    Later regions raise the start floors of earlier beneficiaries. Within a
    region, any job that cannot precede the target inherits a two-job floor.
    The derived bounds use deletion only, so they hold even for tied starts.
    """
    jobs = root.jobs
    starts = baseline.starts
    earliest = {i: c.earliest for i, c in root.evaluate().items()}
    priority = sorted(baseline.order, key=lambda i: earliest[i] - starts[i])
    floors = [j[2] for j in jobs]
    pairs = {}
    for j in priority:
        if earliest[j] >= starts[j]:
            break
        deadline = starts[j]
        # Rows are queried lazily. All two-job bounds use the original clock.
        if j not in pairs:
            pairs[j] = root.child(j).evaluate()
        forced = set()
        adjusted = floors.copy()
        for i, value in pairs[j].items():
            late = max(floors[i], earliest[i]) >= deadline
            if not late:
                if i not in pairs:
                    pairs[i] = root.child(i).evaluate()
                late = pairs[i][j].earliest >= deadline
            if late:
                forced.add(i)
                adjusted[i] = max(adjusted[i], value.earliest)
        modified = [(n, r, adjusted[i], u) for i, (n, r, _, u) in enumerate(jobs)]
        offset = sum(t - job[2] for t, job in zip(adjusted, jobs))
        yield (
            _Region(j, deadline, offset, frozenset(forced)),
            TimeEvaluator(modified, root.capacity, root.delta),
        )
        floors[j] = deadline


def _large_bound(state, candidates):
    """Preemptive single-machine relaxation for jobs strictly larger than M/2.

    Work in doubled time to keep integer instances integral. A large job
    blocks [a-h,a+u+h), h=(n-M/2)*delta. The sum of virtual completions
    minus a fixed offset is twice their total wait.
    """
    releases = []
    correction = other = 0
    for i, c in candidates.items():
        n, _, w, u = state.jobs[i]
        h2 = (2 * n - state.capacity) * state.delta
        if h2 > 0:
            releases.append((2 * c.earliest - h2, 2 * (u + h2)))
            correction += 2 * (w + u) + h2
        else:
            other += c.earliest - w
    if not releases:
        return other
    releases.sort(reverse=True)
    remaining: list[Time] = []
    total = 0
    t = releases[-1][0]
    while releases or remaining:
        if not remaining:
            t = releases[-1][0]
        while releases and releases[-1][0] <= t:
            heappush(remaining, releases.pop()[1])
        work = heappop(remaining)
        if releases and t + work > releases[-1][0]:
            heappush(remaining, t + work - releases[-1][0])
            t = releases[-1][0]
        else:
            t += work
            total += t
    value = total - correction
    if value % 2 == 0:
        return other + value // 2
    return other + Fraction(value, 2)


def _subset_bound(state, candidates):
    """Maximize a channel-work inequality over every subset of pending jobs.

    For a selected subset, shortest missing length first minimizes its sum
    of cumulative reads. Charge unselected jobs their exact individual floor.
    When scanning lengths in descending order, adding a shorter job to a
    k-1 member set increases cumulative work by k copies of its own length.
    """
    kept = min(state.C + 1, sum(job[1] for job in state.jobs))
    offset = (state.pages - state.resident) * state.delta
    cold_offset = (state.pages - kept) * state.delta
    base = 0
    missing, total = [], []
    for i, c in candidates.items():
        n, r, w, _ = state.jobs[i]
        base += c.earliest - w
        if n > r:
            missing.append(((n - r) * state.delta, offset - c.earliest))
        total.append((n * state.delta, cold_offset - c.earliest))
    # The two relaxations use q >= P-R+sum(m) and q >= P-K+sum(n).
    # When kept <= R the second one dominates on every subset.
    extra = _max_extra(total)
    if kept > state.resident:
        extra = max(extra, _max_extra(missing))
    return base + extra


def _max_extra(rows):
    dp = [0]
    for length, credit in sorted(rows, reverse=True):
        dp.append(dp[-1] + len(dp) * length + credit)
        for k in range(len(dp) - 2, 0, -1):
            dp[k] = max(dp[k], dp[k - 1] + k * length + credit)
    return max(dp)


def _bound(state, candidates):
    return state.cost + max(
        state.lower_bound("full"),
        _large_bound(state, candidates),
        _subset_bound(state, candidates),
    )


def _moves(state, candidates, region, *, symmetry=True):
    """All non-symmetric eligible children, with cheap full-plan lower bounds."""
    target = region.target
    waiting = target is not None and state._pending[target]
    times = sorted(c.earliest for c in candidates.values())
    sums = list(accumulate(times, initial=0))
    due = sum(state.jobs[i][2] for i in candidates)
    seen = set()
    for i in state.by_due:
        if i not in candidates:
            continue
        c = candidates[i]
        t = c.earliest
        if waiting and (t >= region.deadline or i in region.after):
            continue
        n, r, w, u = state.jobs[i]
        # In the original problem a fully retained job must start at w in
        # any optimum. Every future ceiling is at least min(C, R+r).
        if region.target is None and n == r and state.C >= state.resident + r and t > w:
            continue
        # Equal resource profiles can be assigned in increasing floor order.
        # Keep the distinguished target separate while its deadline is live.
        key = n, r, u, i == target
        if symmetry and key in seen:
            continue
        seen.add(key)
        k = bisect_left(times, t)
        tail = k * t + sums[-1] - sums[k] - t
        yield i, region.offset + c.cost + tail - (due - w)


def _project(root, baseline, base):
    """Eliminate the beneficiary by taking a disjunctive bound per first job.

    Minimize over *all* eligible identities before applying symmetry. The
    projected tree uses the original clocks and stores each prefix only once.
    """
    first = [baseline.cost] * len(root.jobs)
    regions = 0
    for region, state in _regions(root, baseline):
        regions += 1
        candidates = state.evaluate()
        lower = max(base, region.offset + _bound(state, candidates))
        if lower >= baseline.cost:
            continue
        for i, cheap in _moves(state, candidates, region, symmetry=False):
            first[i] = min(first[i], max(lower, cheap))
    return first, regions


def _earlier(a, b):
    """Compare two grouped release streams without expanding pages."""
    if b is None:
        return True
    if a is None or a.last > b.last or a.cost > b.cost:
        return False
    pos = available = 0
    for time, size in b.releases:
        while pos < len(a.releases) and a.releases[pos][0] <= time:
            available += a.releases[pos][1]
            pos += 1
        available -= size
        if available < 0:
            return False
    return True


def _dominates(a, b, hot):
    # Called only with equal served sets, region and C. The C track also
    # represents every K between prefix hot demand and C when C exceeds it.
    return _earlier(a._tracks[0], b._tracks[0]) and (
        b.C >= hot or _earlier(a._tracks[1], b._tracks[1])
    )


def optimize(
    jobs,
    capacity,
    delta=1,
    *,
    order=None,
    max_expansions=None,
    conditioned=True,
    refine=True,
):
    """Return a feasible plan and a certified lower bound on global minimum wait.

    Pass the original order as a permutation. By default use the existing
    guarded prefix planner. The budget counts expanded prefixes, excluding
    optional relocation and root bounds. No budget means run to a proof.
    conditioned=True projects the original timetable onto first moves,
    False disables projection, and "split" searches separate regions.
    """
    if max_expansions is not None and (
        type(max_expansions) is not int or max_expansions < 0
    ):
        raise ValueError("Expected a nonnegative integer expansion budget or None")
    if conditioned not in (True, False, "split"):
        raise ValueError("Unknown time conditioning mode")
    jobs = tuple(tuple(j) for j in jobs)
    best = (
        solve_with_prefixes(jobs, capacity, delta)
        if order is None
        else page.fixed(jobs, capacity, order, delta)
    )
    if not best.cost:
        return Result(best, 0, 0, 0, 0)
    root = TimeEvaluator(jobs, capacity, delta)
    base = _bound(root, root.evaluate())
    if base >= best.cost:
        return Result(best, best.cost, 0, 0, 0)
    if refine:
        best, _, _ = descend(jobs, capacity, delta, best)
        if base >= best.cost:
            return Result(best, best.cost, 0, 0, 0)
    frontier: list[tuple] = []
    serial = count()
    expanded = dominated = n_regions = 0
    hot = sum(j[1] for j in jobs)
    labels: dict[tuple, list] = {}

    def enqueue(region, state, prefix, mask, parent_bound):
        candidates = state.evaluate()
        j = region.target
        if j in candidates and candidates[j].earliest >= region.deadline:
            return
        lower = max(parent_bound, region.offset + _bound(state, candidates))
        if lower < best.cost:
            heappush(
                frontier,
                (lower, -len(prefix), next(serial), region, state, prefix, mask),
            )

    first = None
    if conditioned == "split":
        for region, state in _regions(root, best):
            n_regions += 1
            enqueue(region, state, (), 0, base)
    else:
        if conditioned:
            first, n_regions = _project(root, best, base)
            base = min(first)
        if base < best.cost:
            heappush(
                frontier,
                (base, 0, next(serial), _Region(None, 0, 0, frozenset()), root, (), 0),
            )

    def try_order(candidate):
        nonlocal best
        if candidate != best.order:
            # Undo all temporary floors and optimize retention from scratch.
            plan = page.fixed(jobs, capacity, candidate, delta)
            if plan.cost < best.cost:
                best = plan

    while frontier and frontier[0][0] < best.cost:
        if max_expansions is not None and expanded == max_expansions:
            break
        lower, _, _, region, state, prefix, mask = heappop(frontier)
        # Only previously expanded states may serve as witnesses. Their
        # children have already been accounted for in the global frontier.
        bucket = labels.setdefault((region.target, mask, state.C), [])
        if any(_dominates(old, state, hot) for old in bucket):
            dominated += 1
            continue
        bucket[:] = [old for old in bucket if not _dominates(state, old, hot)]
        bucket.append(state)
        expanded += 1
        completion = prefix + tuple(i for i in best.order if state._pending[i])
        try_order(completion)
        if lower >= best.cost:
            continue
        for i, cheap in _moves(state, state.evaluate(), region):
            if not prefix and first is not None:
                cheap = max(cheap, first[i])
            if cheap >= best.cost:
                continue
            path = (*prefix, i)
            if len(path) >= len(jobs) - 1:
                try_order(
                    path + tuple(k for k in best.order if k != i and state._pending[k])
                )
            else:
                enqueue(
                    region, state.child(i), path, mask | (1 << i), max(cheap, lower)
                )
    lower = min(best.cost, frontier[0][0]) if frontier else best.cost
    return Result(best, lower, expanded, n_regions, dominated)
