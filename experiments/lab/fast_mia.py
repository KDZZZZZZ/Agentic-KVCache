"""Exact shortcuts for MIA eviction scoring. Only used in the formal MIA grid."""

from pathlib import Path
from unittest.mock import patch

import engine as e
import paper_policies as paper

ORIGINAL = paper.PaperState.mia
SOURCE = Path(__file__).resolve()


def quick(self, i, need, lru, available, n, hot, due, now, reads):
    # No eviction is needed on demand. Future admissions still use the
    # original lane-harm test below.
    if due[i] <= now and not need:
        return {}, True
    # If all eligible victims are due, their weights equal d. The sum of
    # signed changes is zero. The nonnegative harm penalty leaves LRU best.
    # Check exact binary representability of all integer sums first.
    if (
        due[i] <= now
        and self.beta >= 0
        and type(self.d) is int
        and self.d * 2 * need < 2**53
        and all(due[v] <= now for v in lru)
    ):
        return paper.drop_in_order(lru, available, need), True
    if not need or len(lru) < 5:
        return ORIGINAL(self, i, need, lru, available, n, hot, due, now, reads)
    d = self.d
    weights = {v: paper.exp(-max(0, due[v] - now) / self.tau) * d for v in lru}
    ref = paper.drop_in_order(lru, available, need)
    by_cost = sorted(lru, key=lambda v: (self.protected_until[v] > now, weights[v], v))

    # The original extra permutations put a victim capable of covering all
    # the demand first. Every such permutation yields a one-entry drop set.
    def trials():
        yield paper.drop_in_order(by_cost, available, need)
        yield paper.drop_in_order(reversed(lru), available, need)
        for v in lru:
            if available[v] >= need:
                yield {v: need}

    best, score = ref, 0.0
    rank = {v: k for k, v in enumerate(lru)}
    for trial in trials():
        if sum(trial.values()) < need:
            continue
        # Preserve the same floating-point summation order. Omitted terms are zero.
        diff = sorted(ref.keys() | trial.keys(), key=rank.__getitem__)
        changes = [(ref.get(v, 0) - trial.get(v, 0)) * weights[v] for v in diff]
        value = sum(changes) - self.beta * sum(max(0, -x) for x in changes) - paper.EPS
        if value > score:
            best, score = trial, value
    if due[i] <= now:
        return best, True
    lane = reads * d
    miss = n[i] - hot[i]
    w = max(0, due[i] - now)
    demand = paper.mia_loss(w, miss, d, tau=self.tau)
    early = paper.mia_loss(w, max(0, miss - reads), d, q=lane, tau=self.tau)
    harm = sum(weights[v] * k for v, k in best.items())

    def loss(v, q):
        return paper.mia_loss(max(0, due[v] - now), n[v] - hot[v], d, q=q, tau=self.tau)

    lane_harm = sum(max(0, loss(v, lane) - loss(v, 0)) for v in lru)
    return best, demand - early > (1 + self.beta) * (harm + lane_harm) + paper.EPS


def run(task):
    spec = task[0]
    if spec["method"] != "MIA-style":
        return e.run(task)
    if e.sha(SOURCE) != spec["mia_source"]:
        raise ValueError("Eviction scorer changed during run")
    with patch.object(paper.PaperState, "mia", quick):
        return e.run(task)
