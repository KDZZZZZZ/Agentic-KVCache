"""Window scoring and grouped-read oracle tests. No future trace data are used."""

import random
import unittest
from itertools import permutations
from types import SimpleNamespace

import horizon_order as horizon
import kv_order_search as search

page = search.page


class HorizonTests(unittest.TestCase):
    def test_window_takes_priority_over_complete_cost(self):
        # fresh900 case 14. The fully retained request due at 25 is not a missing return.
        jobs = (
            (1, 1, 60, 1),
            (4, 1, 26, 10),
            (3, 0, 55, 6),
            (1, 1, 25, 19),
            (2, 1, 54, 21),
        )
        end = horizon.horizon(jobs, [r for _, r, _, _ in jobs], 3)
        self.assertEqual(end, 26)
        plans = list(horizon.accepted_plans(jobs, 4, 3))
        self.assertEqual(
            [(horizon.window_wait(jobs, p.starts, end), p.cost) for p in plans],
            [(0, 92), (1, 28)],
        )
        self.assertEqual(horizon.select(jobs, 4, 3), plans[0])
        self.assertEqual(plans[-1], search.solve("Dynasearch-1T", jobs, 4, 3))

    def test_first_keeps_protection_even_when_new_canonical_cut_differs(self):
        jobs = (
            (7, 1, 11, 20),
            (2, 0, 0, 13),
            (4, 0, 0, 2),
            (5, 1, 0, 1),
            (5, 2, 0, 18),
            (5, 5, 0, 18),
            (6, 2, 8, 3),
        )
        old = horizon.decide(jobs, 11, 3)
        new = horizon.decide(jobs, 11, 3, adjust_first=True)
        self.assertEqual(old.order, (5, 2, 1, 4, 3, 6, 0))
        self.assertEqual(new.order, (5, 1, 2, 4, 3, 6, 0))
        self.assertEqual(new.keep, old.keep)
        self.assertNotEqual(new.keep, page.fixed(jobs, 11, new.order, 3).keep)
        self.assertEqual(new.delay, (0,) * len(jobs))

    def test_first_respects_boundaries_and_stable_ties(self):
        def first(jobs, capacity):
            plan = SimpleNamespace(
                keep=tuple(j[1] for j in jobs), order=tuple(range(len(jobs)))
            )
            return horizon.first_read(jobs, capacity, 1, plan)

        # Equal to H does not save waiting area. Neither does an unavailable slot.
        self.assertEqual(first([(3, 0, 1, 8), (1, 0, 0, 5)], 3), (0, 1))
        self.assertEqual(
            first([(2, 0, 5, 8), (1, 0, 0, 5), (2, 2, 0, 4)], 2), (0, 1, 2)
        )
        # A fully retained zero-time release makes the same insertion feasible.
        self.assertEqual(
            first([(2, 0, 5, 8), (1, 0, 0, 5), (2, 2, 0, 0)], 2), (1, 0, 2)
        )
        self.assertEqual(
            first([(3, 0, 6, 0), (1, 0, 0, 5), (1, 0, 0, 6)], 3), (1, 0, 2)
        )
        for jobs in ([(1, 1, 0, 0)], [(2, 0, 0, 0)], [(2, 0, 1, 0)]):
            self.assertEqual(horizon.decide(jobs, 2, 1, adjust_first=True).order, (0,))

    def test_path_and_optimal_first_read_by_enumeration(self):
        rng = random.Random(7743)
        moves = ties = 0
        for _ in range(100):
            n, cap, d = rng.randint(2, 6), rng.randint(2, 15), rng.randint(1, 5)
            jobs = []
            free = cap
            for _ in range(n):
                size = rng.randint(1, cap)
                hot = rng.randint(0, min(size, free))
                free -= hot
                due = 0 if rng.random() < 0.55 else rng.randint(1, 50)
                jobs.append((size, hot, due, rng.randint(0, 40)))

            plans = list(horizon.accepted_plans(jobs, cap, d))
            self.assertEqual(plans[-1], search.solve("Dynasearch-1T", jobs, cap, d))
            self.assertLessEqual(len(plans), 4)
            end = horizon.horizon(jobs, [j[1] for j in jobs], d)
            areas = [horizon.window_wait(jobs, p.starts, end) for p in plans]
            if len(plans) > 1 and len(set(areas)) == 1:
                ties += 1
                self.assertEqual(horizon.select(jobs, cap, d), plans[-1])

            # Include arbitrary nonoptimal seeds to exercise head changes frequently.
            p = page.fixed(jobs, cap, rng.sample(range(n), n), d)
            order = horizon.first_read(jobs, cap, d, p)
            readers = tuple(i for i in order if jobs[i][0] > p.keep[i])
            if not readers:
                continue
            end = horizon.horizon(jobs, p.keep, d)
            retained = tuple(i for i in order if i not in readers)

            def wait(queue):
                _, starts, _ = page.replay(jobs, cap, queue, p.keep, d)
                return horizon.window_wait(jobs, starts, end)

            best = best_with_head = float("inf")
            for queue in permutations(readers):
                try:
                    score = wait(queue + retained)
                except ValueError:  # Frozen retention can deadlock another read order.
                    continue
                best = min(best, score)
                if queue[0] == readers[0]:
                    best_with_head = min(best_with_head, score)
            self.assertEqual(best, best_with_head)
            if order != p.order:
                moves += 1
                self.assertLess(wait(order), wait(p.order))
        self.assertGreater(moves, 0)
        self.assertGreater(ties, 0)


if __name__ == "__main__":
    unittest.main()
