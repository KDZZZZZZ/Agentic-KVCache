"""Small independent neighborhood oracles and regression tests, CPU only."""

from heapq import heappop, heappush
import random
import unittest
from unittest.mock import patch

import kv_order_search as planner

page = planner.page


def rotations(p):
    """Literal block decomposition, independent of the native graph."""
    if not p:
        yield ()
        return
    for end in range(1, len(p) + 1):
        head = p[:end]
        for rest in rotations(p[end:]):
            yield head[1:] + head[:1] + rest
            if end > 2:
                yield head[-1:] + head[:-1] + rest


def optimistic(jobs, capacity, delta, order):
    """Expand released slots page by page, only for tiny instances."""
    releases = []
    free = capacity
    clock = total = last = missing = 0
    for i in order:
        n, r, w, u = jobs[i]
        for _ in range(n):
            if free:
                free -= 1
            else:
                clock = max(clock, heappop(releases)) + delta
        missing += n - r
        last = max(last, w, missing * delta, clock)
        total += last - w
        for _ in range(n):
            heappush(releases, last + u)
    return total


def samples():
    rng = random.Random(12062026)
    for case in range(120):
        size, capacity, d = rng.randint(2, 7), rng.randint(2, 14), rng.randint(1, 5)
        remaining = capacity
        jobs = []
        unit = d if case % 3 == 0 else 1
        for _ in range(size):
            n = rng.randint(1, capacity)
            r = rng.randint(0, min(n, remaining))
            remaining -= r
            jobs.append((n, r, rng.randrange(31) * unit, rng.randrange(31) * unit))
        yield tuple(jobs), capacity, d, tuple(rng.sample(range(size), size))


class OrderSearchTests(unittest.TestCase):
    def test_neighborhood_and_certificates(self):
        truncated = pruned = 0
        for jobs, capacity, delta, order in samples():
            args = jobs, capacity, delta
            values = {
                p: (optimistic(*args, p), page.fixed(jobs, capacity, p, delta).cost)
                for p in rotations(order)
            }
            true_opt = min(v[1] for v in values.values())
            for exact in (False, True):
                optimum = min(v[int(exact)] for v in values.values())
                for width in (0, 1, 3):
                    trial = planner.neighborhood(*args, order, width=width, exact=exact)
                    self.assertEqual(values[trial.plan.order][int(exact)], trial.score)
                    self.assertLessEqual(trial.lower, optimum)
                    self.assertLessEqual(
                        trial.plan.cost - true_opt, trial.ordered_gap_bound
                    )
                    self.assertLessEqual(trial.score, values[order][int(exact)])
                    if not trial.width_drops:
                        self.assertEqual((trial.lower, trial.score), (optimum, optimum))
                    if width == 0:
                        self.assertEqual(trial.width_drops, 0)
                    truncated += trial.width_drops
                    pruned += trial.dominated
        self.assertGreater(truncated, 0)
        self.assertGreater(pruned, 0)

    def test_exact_acceptance_rejects_optimistic_reversal(self):
        jobs = ((3, 1, 29, 22), (5, 3, 7, 3), (3, 3, 30, 12))
        start = (1, 2, 0)
        single = planner.neighborhood(jobs, 7, 7, start, width=0)
        triple = planner.neighborhood(jobs, 7, 7, start, exact=True, width=0)
        self.assertEqual((single.lower, single.score, single.plan.cost), (22, 22, 24))
        self.assertEqual((triple.lower, triple.plan.cost), (23, 23))
        with patch.object(planner, "_clock_order", return_value=start):
            self.assertEqual(planner.solve("Dynasearch-1T", jobs, 7, 7).order, start)

    def test_seed_guards_and_canonical_retention(self):
        for jobs, cap, d, _ in samples():

            def replay(plan):
                return page.replay(jobs, cap, plan.order, plan.keep, d)[0]

            initial = planner._clock_order(jobs, cap, d, memory=True)
            seed = page.fixed(jobs, cap, initial, d)
            for name in planner.NAMES:
                plan = planner.solve(name, jobs, cap, d)
                self.assertEqual(plan, page.fixed(jobs, cap, plan.order, d))
                if name == "FBSC":
                    self.assertLessEqual(replay(plan), replay(seed))
                else:
                    self.assertLessEqual(plan.cost, seed.cost)

    def test_fbsc_moves_and_reoptimizes_retention(self):
        jobs = (
            (8, 0, 348, 45),
            (3, 3, 346, 109),
            (8, 0, 220, 124),
            (3, 0, 389, 59),
            (3, 0, 309, 79),
            (6, 5, 233, 57),
        )
        plan = planner.solve("FBSC", jobs, 8, 10)
        self.assertEqual(plan.order, (5, 4, 1, 3, 0, 2))
        self.assertEqual(plan.keep, (0, 0, 0, 0, 0, 5))
        self.assertEqual(page.replay(jobs, 8, plan.order, plan.keep, 10)[0], 596)

    def test_degenerate_and_invalid_inputs(self):
        for name in planner.NAMES:
            self.assertEqual(planner.solve(name, [(3, 3, 0, 7)], 3).cost, 0)
            self.assertEqual(planner.solve(name, [(3, 0, 0, 7)], 3).cost, 3)
            with self.assertRaises(ValueError):
                planner.solve(name, [(1, 0, 2**62, 0)], 1)
            with self.assertRaises(ValueError):
                planner.solve(name, [(2, 1, 0, 0)], 1)
        with self.assertRaises(ValueError):
            planner.neighborhood([(1, 0, 0, 0)], 1, 1, [4])
        with self.assertRaises(ValueError):
            planner.neighborhood([(1, 0, 0, 0)], 1, 1, [0], width=-1)


if __name__ == "__main__":
    unittest.main()
