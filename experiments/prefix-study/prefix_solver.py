"""Incremental extension costs for the deterministic, private-page KV model.

Reconstructed from *Exact prefix costs for free-order KV cache scheduling*.
Time inputs are integers or fractions. A committed prefix is a planning choice:
its optimal initial retention can change again after appending another request.
"""

from __future__ import annotations

import sys
from bisect import insort
from dataclasses import dataclass
from fractions import Fraction
from math import inf
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parents[1] / "kv-replay" / "kv_experiments"
if str(ARCHIVE) not in sys.path:
    sys.path.insert(0, str(ARCHIVE))
import page

Time = int | Fraction


@dataclass(frozen=True, slots=True)
class Candidate:
    """Exact prefix sum F, minimum possible last start T, and optimistic start v."""

    cost: Time
    earliest: Time
    optimistic: Time
    resource_ready: Time  # Optimistic lane/slot time used by the original tie rule.


@dataclass(frozen=True, slots=True)
class _Track:
    last: Time
    cost: Time
    releases: list[tuple[Time, int]]

    def append(self, start, job):
        size, _, due, use = job
        events = self.releases.copy()
        insort(events, (start + use, size))
        return _Track(start, self.cost + start - due, events)


class _RankScan:
    """H(z) for nondecreasing z, consuming each complete release group once."""

    def __init__(self, events, capacity, delta):
        self.events = events
        self.delta = delta
        self.index = 0
        self.rank = capacity
        self.time = 0

    def at(self, target):
        while target > self.rank and self.index < len(self.events):
            release, count = self.events[self.index]
            start = max(self.time, release)
            if target < self.rank + count:
                return start + (target - self.rank) * self.delta
            self.time = start + count * self.delta
            self.rank += count
            self.index += 1
        return self.time if target <= self.rank else inf


def _last_rank_by_time(events, capacity, delta, deadline):
    """Largest reservation rank that can complete by deadline."""
    rank = capacity
    time = 0
    for release, count in events:
        start = max(time, release)
        available = max(0, (deadline - start) // delta)
        if available < count:
            return rank + available
        rank += count
        time = start + count * delta
    return rank


class PrefixEvaluator:
    """Evaluate every remaining extension or commit any one, each in O(N) time."""

    def __init__(self, jobs, capacity, delta=1):
        self.jobs = tuple(tuple(job) for job in jobs)
        page._check(self.jobs, capacity, delta)
        self.capacity = capacity
        self.delta = delta
        self.pages = 0
        self.resident = 0
        self.lower = 0
        self.ceiling = capacity  # Includes virtual retention for unselected jobs.
        self.cost = 0
        initial = _Track(0, 0, [])
        self._optimistic = initial
        self._tracks = (initial, None)  # No physical track at an initial K=M+1.
        self._pending = [True] * len(self.jobs)
        self._by_size = sorted(range(len(self.jobs)), key=lambda i: self.jobs[i][0])
        self._suffix_indices = None

    @property
    def L(self):
        return self.lower

    @property
    def C(self):
        return self.ceiling

    def _optimistic_state(self):
        return self.pages, self.resident, self._optimistic.last, self._optimistic.releases

    def evaluate(self):
        """Map each pending original job index to its exact hypothetical extension."""
        candidates = {}
        track_scans = [
            (self.ceiling + offset, track, _RankScan(track.releases, self.capacity, self.delta))
            for offset, track in enumerate(self._tracks) if track is not None
        ]
        optimistic_rows = page._candidates(
            self.jobs, self._pending, self._by_size, self.capacity,
            self.delta, self._optimistic_state(),
        )
        for i, optimistic, lane, slots in optimistic_rows:
            size, _, due, _ = self.jobs[i]
            demand = self.pages + size
            lower = max(self.lower, demand - optimistic // self.delta)
            earliest = optimistic
            cost = self._optimistic.cost + optimistic - due
            if lower > self.ceiling:
                # All crossing extensions use the same two K's and target rank.
                earliest = cost = inf
                for kept, track, scan in track_scans:
                    start = max(track.last, due, (demand - kept) * self.delta, scan.at(demand))
                    earliest = min(earliest, start)
                    cost = min(cost, track.cost + start - due)
            candidates[i] = Candidate(cost, earliest, optimistic, max(lane, slots))
        return candidates

    def commit(self, i):
        """Extend the planning prefix. A previous call to evaluate is optional."""
        if type(i) is not int or not 0 <= i < len(self.jobs) or not self._pending[i]:
            raise ValueError("Expected an unselected job index")
        job = self.jobs[i]
        size, hot, due, _ = job
        pages = self.pages + size
        resident = self.resident + hot
        previous = self._optimistic
        slots = _RankScan(previous.releases, self.capacity, self.delta).at(pages)
        optimistic = max(previous.last, due, (pages - resident) * self.delta, slots)
        last_rank = _last_rank_by_time(previous.releases, self.capacity, self.delta, optimistic)
        ceiling = min(self.ceiling, resident + last_rank - pages)
        lower = max(self.lower, pages - optimistic // self.delta)

        # When C drops, both new totals attained the old optimistic vector.
        bases = (previous, previous) if ceiling < self.ceiling else self._tracks
        tracks = []
        for offset, base in enumerate(bases):
            kept = ceiling + offset
            if base is None or kept > self.capacity:
                tracks.append(None)
                continue
            target = pages + max(0, kept - resident)
            slots = _RankScan(base.releases, self.capacity, self.delta).at(target)
            start = max(base.last, due, (target - kept) * self.delta, slots)
            tracks.append(None if start == inf else base.append(start, job))

        self._optimistic = previous.append(optimistic, job)
        self._tracks = tuple(tracks)
        self._pending[i] = False
        self.pages, self.resident = pages, resident
        self.lower, self.ceiling = lower, ceiling
        self.cost = (self._optimistic.cost if lower <= ceiling else
                     min(track.cost for track in tracks if track is not None))

    def _suffix_score(self, i, candidate):
        """Joint prefix cost plus the given optimistic lower bound on the suffix."""
        if self._suffix_indices is None:
            # Same stable keys as page._indices, reusing the existing size order.
            jobs = self.jobs
            ids = range(len(jobs))
            solo = [max(due, (size - hot) * self.delta) for size, hot, due, _ in jobs]
            self._suffix_indices = (
                solo, self._by_size,
                sorted(ids, key=lambda j: jobs[j][0] - jobs[j][1]),
                sorted(ids, key=solo.__getitem__),
                sorted(ids, key=lambda j: jobs[j][3]),
                sorted(ids, key=lambda j: solo[j] + jobs[j][3]),
            )
        after = page._next(self.jobs, self._optimistic_state(), i, candidate.optimistic)
        remaining = self._pending.copy()
        remaining[i] = False
        singles = page._candidates(
            self.jobs, remaining, self._by_size, self.capacity, self.delta, after,
        )
        individual = sum(ready for _, ready, _, _ in singles)
        rank = page._batch_bound(self.jobs, remaining, self.capacity, self.delta, after, self._suffix_indices)
        return candidate.cost + self.jobs[i][2] + max(individual, rank)

    def choose_next(self, candidates):
        """Choose by exact ready/release events, retaining the archived tie rules."""
        def ready_key(i):
            size, _, due, use = self.jobs[i]
            child = candidates[i]
            return child.earliest, child.earliest + use, child.resource_ready, due, size, i

        first = min(candidates, key=ready_key)
        release = min(candidates, key=lambda i: (candidates[i].earliest + self.jobs[i][3], ready_key(i)))
        if first == release:
            return first
        return min((first, release), key=lambda i: (self._suffix_score(i, candidates[i]), ready_key(i)))


def exact_order(jobs, capacity, delta=1):
    """Two-event heuristic using exact prefix costs, without the zero-wait shortcut."""
    state = PrefixEvaluator(jobs, capacity, delta)
    order = []
    for _ in state.jobs:
        choice = state.choose_next(state.evaluate())
        state.commit(choice)
        order.append(choice)
    return tuple(order)


def solve_with_prefixes(jobs, capacity, delta=1):
    """Keep the better full plan. The free order wins positive-cost ties."""
    jobs = tuple(jobs)
    by_return = sorted(range(len(jobs)), key=lambda i: jobs[i][2])
    plan = page.fixed(jobs, capacity, by_return, delta)
    if plan.cost == 0:
        return plan
    candidate = page.fixed(jobs, capacity, exact_order(jobs, capacity, delta), delta)
    return plan if plan.cost < candidate.cost else candidate
