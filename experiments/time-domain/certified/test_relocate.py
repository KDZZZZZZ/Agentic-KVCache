"""Exhaustive relocation checks against per-page, all-retention-total scoring."""

import random
import unittest
from fractions import Fraction
from itertools import permutations
from unittest.mock import patch

from relocate import descend, improve, insertion_bounds, page
from check_policy import boundary_case, random_case, slow_child
from oracle import oracle


class RelocationTests(unittest.TestCase):
    def neighborhood(self, jobs, m, d, order):
        scores = {order: slow_child(jobs, m, d, order)[0]}
        for pos, job in enumerate(order):
            rest = order[:pos] + order[pos + 1 :]
            bounds = list(insertion_bounds(jobs, m, d, order, job))
            self.assertEqual(len(bounds), len(order))
            for k, lower in enumerate(bounds):
                candidate = rest[:k] + (job,) + rest[k:]
                if candidate not in scores:
                    scores[candidate] = slow_child(jobs, m, d, candidate)[0]
                self.assertLessEqual(
                    lower, scores[candidate], (jobs, m, d, order, job, k)
                )
        self.assertEqual(len(scores) - 1, max(0, len(order) - 1) ** 2)
        return scores

    def check_pass(self, jobs, m, d, seed):
        scores = self.neighborhood(jobs, m, d, seed.order)
        with patch.object(page, "fixed", wraps=page.fixed) as calls:
            best, trials = improve(jobs, m, d, seed)
        self.assertEqual(calls.call_count, trials)
        self.assertLessEqual(trials, len(scores) - 1)
        self.assertEqual(best.cost, min(scores.values()))
        self.assertEqual(best.cost, scores[best.order])
        self.assertEqual(best, page.fixed(jobs, m, best.order, d))
        if best.cost == seed.cost:
            self.assertEqual(best, seed)
        return best, trials

    def test_every_order_and_both_adjacent_generators(self):
        jobs = [(2, 1, 8, 14), (2, 1, 9, 4), (1, 0, 5, 0), (1, 0, 3, 16)]
        for order in permutations(range(4)):
            self.check_pass(jobs, 2, 3, page.fixed(jobs, 2, order, 3))

    def test_empty_zero_wait_one_job_and_positive_ties(self):
        for jobs in ([], [(1, 1, 0, 0)], [(1, 0, 0, 0)], [(1, 0, 0, 0)] * 4):
            seed = page.fixed(jobs, 1, tuple(reversed(range(len(jobs)))))
            self.assertEqual(self.check_pass(jobs, 1, 1, seed)[0], seed)
            self.assertEqual(descend(jobs, 1, 1, seed)[0], seed)

    def test_fractional_and_endpoint_cases(self):
        rng = random.Random(91515)
        for make in (boundary_case, random_case):
            for _ in range(18):
                jobs, m, d = make(rng)
                jobs = [(n, r, Fraction(w, 7), Fraction(u, 5)) for n, r, w, u in jobs]
                order = tuple(rng.sample(range(len(jobs)), len(jobs)))
                delta = Fraction(d, 3)
                seed = page.fixed(jobs, m, order, delta)
                first, _ = self.check_pass(jobs, m, delta, seed)
                final, _, _ = descend(jobs, m, delta, seed)
                self.assertLessEqual(final.cost, first.cost)
                scores = self.neighborhood(jobs, m, delta, final.order)
                self.assertEqual(final.cost, min(scores.values()))

    def test_all_insertions_beyond_small_oracle_sizes(self):
        rng = random.Random(917318)
        for count in (9, 12, 16, 24, 32):
            for m in (1, 7, 13):
                jobs = []
                free = m
                for _ in range(count):
                    n = rng.randint(1, m)
                    r = rng.randint(0, min(n, free))
                    free -= r
                    jobs.append((n, r, rng.randrange(6 * count), rng.randrange(20)))
                rng.shuffle(jobs)
                d = rng.randint(1, 7)
                order = tuple(rng.sample(range(count), count))
                self.check_pass(jobs, m, d, page.fixed(jobs, m, order, d))

    def test_trial_cap_and_multiple_strict_passes(self):
        jobs = [(n, 0, 0, 0) for n in range(6, 0, -1)]
        seed = page.fixed(jobs, 21, range(6))
        scores = self.neighborhood(jobs, 21, 1, seed.order)
        for limit in (0, 1, 2, 100):
            plan, trials = improve(jobs, 21, 1, seed, limit=limit)
            self.assertLessEqual(trials, limit)
            self.assertLessEqual(plan.cost, seed.cost)
            self.assertEqual(plan.cost, scores[plan.order])
            if not limit:
                self.assertEqual(plan, seed)
        for invalid in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                improve(jobs, 21, 1, seed, limit=invalid)

        # Check each intermediate pass against every relocation on its own seed.
        path = [seed]
        counts = []

        def checked_pass(jobs, m, d, current):
            self.assertEqual(current, path[-1])
            best, trials = self.check_pass(jobs, m, d, current)
            counts.append(trials)
            if current.cost != best.cost:
                self.assertLess(best.cost, current.cost)
                path.append(best)
            return best, trials

        with patch("relocate.improve", side_effect=checked_pass):
            final, passes, trials = descend(jobs, 21, 1, seed)
        self.assertGreater(len(path), 2)
        self.assertEqual((final, passes, trials), (path[-1], len(counts), sum(counts)))
        self.assertEqual(final.order, tuple(reversed(seed.order)))
        self.assertEqual(
            final.cost, min(self.neighborhood(jobs, 21, 1, final.order).values())
        )

    def test_hot_rescue_and_strict_local_trap(self):
        hot = [(2, 2, 1, 2), (1, 0, 0, 1)] + [(1, 0, 5 + k, 1) for k in range(4)]
        seed = page.fixed(hot, 2, (1, 0, 2, 3, 4, 5))
        best, _ = self.check_pass(hot, 2, 1, seed)
        self.assertEqual((seed.cost, best.cost, best.K), (7, 4, 2))
        trap = [(1, 0, w, u) for w, u in ((1, 8), (9, 1), (3, 2), (7, 4))]
        seed = page.fixed(trap, 1, range(4))
        final, _, _ = descend(trap, 1, 1, seed)
        self.assertEqual(final, seed)
        self.assertEqual((final.cost, oracle(trap, 1)), (18, 16))
        scores = self.neighborhood(trap, 1, 1, final.order)
        del scores[final.order]
        self.assertGreater(min(scores.values()), final.cost)


if __name__ == "__main__":
    unittest.main()
