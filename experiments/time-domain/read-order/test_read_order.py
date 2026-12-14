"""Independent all-trims, interleaved-page checks for the last-read theorem."""

import random
import unittest
from fractions import Fraction
from itertools import permutations, product
from math import comb, factorial, inf

from read_order import fixed_read, page, project


def page_optima(jobs, capacity, delta):
    """Map every possible last-page order to its best attainable wait.

    For a specified page sequence each read can start as soon as a slot is
    free. Moving it earlier only advances its completion and eventual release.
    No restriction on the next page, including reads of later finishers.
    """
    optima: dict[tuple, int | Fraction] = {}

    def visit(now, loaded, releases, order, cost):
        if all(count == -1 for count in loaded):
            optima[order] = min(optima.get(order, inf), cost)
            return
        occupied = sum(c for c in loaded if c >= 0) + sum(
            n for t, n in releases if t > now
        )
        if occupied >= capacity:
            now = min((t for t, _ in releases if t > now), default=inf)
            if now == inf:
                return
        done = now + delta
        for i, count in enumerate(loaded):
            if count < 0:
                continue
            size, _, due, hold = jobs[i]
            after = loaded.copy()
            if count + 1 < size:
                after[i] += 1
                visit(done, after, releases, order, cost)
            else:
                after[i] = -1
                start = max(done, due)
                events = releases + [(start + hold, size)]
                visit(done, after, events, order + (i,), cost + start - due)

    for keep in product(*(range(hot + 1) for _, hot, _, _ in jobs)):
        releases = []
        loaded = list(keep)
        for i, (size, _, due, hold) in enumerate(jobs):
            if keep[i] == size:
                loaded[i] = -1
                releases.append((due + hold, size))
        visit(0, loaded, releases, (), 0)
    return optima


class ReadOrderTests(unittest.TestCase):
    def check_oracle(self, jobs, capacity, delta):
        optima = page_optima(jobs, capacity, delta)
        # Holding any subset of fully hot requests is feasible: trim the
        # remaining ones to zero and wait for the held pages if needed.
        full = sum(n == r for n, r, _, _ in jobs)
        expected = sum(
            comb(full, h) * factorial(len(jobs) - h) for h in range(full + 1)
        )
        self.assertEqual(len(optima), expected)
        for readers, cost in optima.items():
            plan = fixed_read(jobs, capacity, readers, delta)
            self.assertEqual(plan.cost, cost, (jobs, capacity, delta, readers))
            self.assertEqual(plan.order, readers)
            self.assertLessEqual(plan.L, plan.U + 1)
            self.assertIn(sum(plan.keep[i] for i in readers), (plan.L, plan.U))
            for i, (size, hot, _, _) in enumerate(jobs):
                self.assertTrue(0 <= plan.keep[i] <= hot)
                self.assertEqual(plan.keep[i] < size, i in readers)
            held = tuple(i for i in range(len(jobs)) if i not in readers)
            replay = page.replay(jobs, capacity, readers + held, plan.keep, delta)
            self.assertEqual(replay[:2], (cost, plan.starts))
        for order in permutations(range(len(jobs))):
            seed = page.fixed(jobs, capacity, order, delta)
            readers = tuple(i for i in order if seed.keep[i] < jobs[i][0])
            lifted = project(jobs, capacity, delta, seed)
            self.assertLessEqual(lifted.cost, optima[readers])
            self.assertLessEqual(optima[readers], seed.cost)
            self.assertEqual(lifted, page.fixed(jobs, capacity, lifted.order, delta))
        return len(optima)

    def test_all_last_read_orders(self):
        rng = random.Random(1212026)
        cases = 0
        for case in range(120):
            capacity = free = rng.randint(1, 4)
            delta: int | Fraction = rng.randint(1, 5)
            jobs = []
            for _ in range(3):
                size = rng.randint(1, min(capacity, 3))
                hot = rng.randint(0, min(size, free))
                free -= hot
                due: int | Fraction = rng.randrange(15)
                hold: int | Fraction = rng.randrange(8)
                if case % 3 == 0:
                    due, hold = Fraction(due, 3), Fraction(hold, 5)
                jobs.append((size, hot, due, hold))
            if case % 3 == 0:
                delta = Fraction(delta, 2)
            cases += self.check_oracle(jobs, capacity, delta)
        self.assertEqual(cases, 965)

    def test_empty_fully_hot_and_no_free_slot(self):
        self.check_oracle([], 1, 1)
        self.check_oracle([(1, 1, 2, 4), (1, 1, 0, 0)], 2, 3)
        self.check_oracle([(2, 2, 8, 0), (1, 0, 0, 0)], 2, 2)

    def test_crossing_endpoints(self):
        jobs = [(1, 0, 0, 1), (1, 0, 0, 0), (2, 1, 0, 0)]
        self.check_oracle(jobs, 2, 5)
        plan = fixed_read(jobs, 2, (0, 1, 2), 5)
        self.assertEqual((plan.L, plan.U, plan.cost), (1, 0, 32))

    def test_optimizing_retention_beats_replay_projection(self):
        jobs = [
            (3, 2, 31, 59),
            (2, 2, 76, 99),
            (3, 2, 74, 5),
            (6, 2, 214, 143),
            (3, 0, 189, 33),
        ]
        seed = page.fixed(jobs, 8, (1, 4, 2, 3, 0), 9)
        cost, starts, _ = page.replay(jobs, 8, seed.order, seed.keep, 9)
        replay = page.fixed(jobs, 8, sorted(seed.order, key=starts.__getitem__), 9)
        read = fixed_read(jobs, 8, (4, 2, 3, 0), 9)
        lifted = project(jobs, 8, 9, seed)
        self.assertEqual((seed.cost, cost, replay.cost), (484, 479, 371))
        self.assertEqual((read.cost, lifted.cost), (369, 369))
        self.assertEqual(lifted.order, (2, 1, 4, 3, 0))

    def test_invalid_reader_sequences(self):
        jobs = [(1, 0, 1, 1), (1, 1, 0, 0)]
        for readers in ((), (1,), (0, 0), (0, 2), (0, -1), (False,)):
            with self.assertRaises(ValueError):
                fixed_read(jobs, 2, readers)


if __name__ == "__main__":
    unittest.main()
