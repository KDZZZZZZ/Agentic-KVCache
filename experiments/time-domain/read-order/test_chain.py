"""Check every insertion, and every break point of the waiting-area curves."""

import random
import unittest
from fractions import Fraction
from itertools import product

import area_guard
import chain_read
import read_guard
from chain_read import bounds, improve, page, solve_with_prefixes
from check_policy import random_case, slow_child
from relocate import insertion_bounds


class ChainTests(unittest.TestCase):
    def test_all_cuts(self):
        rng = random.Random(770121)
        tightened = cuts = 0
        for trial in range(150):
            jobs, cap, d = random_case(rng)
            if trial % 3 == 0:
                jobs = [(n, r, Fraction(w, 3), Fraction(u, 2)) for n, r, w, u in jobs]
                d = Fraction(d, 5)
            order = tuple(range(len(jobs)))
            for j in order:
                rest = tuple(i for i in order if i != j)
                actual = list(bounds(jobs, cap, d, order, j))
                old = list(insertion_bounds(jobs, cap, d, order, j))
                self.assertEqual([v[0] for v in actual], old)
                for k, (lower, chain) in enumerate(actual):
                    moved = rest[:k] + (j,) + rest[k:]
                    cost, _ = slow_child(jobs, cap, d, moved)
                    self.assertLessEqual(lower, chain)
                    self.assertLessEqual(chain, cost, (jobs, cap, d, j, k))
                    tightened += lower < chain
                    cuts += 1
        self.assertGreater(cuts, 3000)
        self.assertGreater(tightened, 0)

    def test_horizons(self):
        # Piecewise linearity means testing every knot is enough.
        vectors = list(product(range(4), repeat=3))
        for a in vectors:
            for b in vectors:
                direct = all(
                    sum(min(x, t) for x in a) <= sum(min(x, t) for x in b)
                    for t in a + b
                )
                self.assertEqual(area_guard.dominates(a, b), direct)
        self.assertFalse(area_guard.dominates([2, 3], [1, 5]))

    def test_guarantees(self):
        rng = random.Random(6327)
        cases = [
            ([], 1, 1),
            ([(1, 0, 0, 0)], 1, 1),
            ([(1, 1, 0, 1), (1, 0, 2, 0)], 1, 1),
        ]
        cases.extend(random_case(rng) for _ in range(160))
        for jobs, cap, d in cases:
            args = jobs, cap, d
            seed = solve_with_prefixes(*args)
            prev, _ = improve(*args, seed, limit=1)
            base_wait, base_starts, _ = page.replay(jobs, cap, seed.order, seed.keep, d)
            for module in (chain_read, read_guard, area_guard):
                result = module.solve(*args)
                self.assertEqual(result, page.fixed(jobs, cap, result.order, d))
                self.assertLessEqual(result.cost, seed.cost)
                if module is chain_read:
                    self.assertLessEqual(result.cost, prev.cost)
                elif result != seed:
                    wait, starts, _ = page.replay(
                        jobs, cap, result.order, result.keep, d
                    )
                    self.assertLess(wait, base_wait)
                    if module is read_guard:
                        self.assertGreaterEqual(result.K, seed.K)
                    else:
                        self.assertTrue(area_guard.dominates(starts, base_starts))


if __name__ == "__main__":
    unittest.main()
