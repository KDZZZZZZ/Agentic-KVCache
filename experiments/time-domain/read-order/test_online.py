"""Online equivalence, crossing fallback, retention, and replay invariants."""

import random
import unittest
from fractions import Fraction
from unittest.mock import patch

import lazy_prefix as lazy
from fast_candidate import repair as head
from keep_candidate import repair as keep
from online_cut import solve
from prefix_solver import exact_order, page, solve_with_prefixes
from replan_candidate import repair as pair


def snapshots(count):
    rng = random.Random(54109)
    yield (), 1, 1
    yield ((2, 2, 0, 0), (2, 0, 0, 0), (2, 0, 0, 0)), 2, 1
    for t in range(count):
        cap = spare = rng.randint(1, 17)
        scale = [1, Fraction(2, 3), Fraction(1, 5)][t % 3]
        d = rng.randint(1, 6) * scale
        jobs = []
        for _ in range(rng.randrange(1, 12)):
            size = rng.randint(1, cap)
            hot = rng.randint(0, min(spare, size))
            spare -= hot
            jobs.append(
                (size, hot, scale * rng.randrange(35), scale * rng.randrange(25))
            )
        rng.shuffle(jobs)
        yield tuple(jobs), cap, d


class TestOnline(unittest.TestCase):
    def test_equivalence(self):
        with patch.object(lazy, "_finish", wraps=lazy._finish) as fallback:
            for args in snapshots(2500):
                self.assertEqual(lazy.choose_order(*args), exact_order(*args), args)
                self.assertEqual(lazy.solve(*args), solve_with_prefixes(*args), args)
            self.assertGreater(fallback.call_count, 0)
            self.assertLess(fallback.call_count, 2 * 2502)

    def test_repair(self):
        changed = [0, 0, 0]
        for args in snapshots(750):
            jobs, cap, d = args
            base = lazy.solve(*args)
            plans = [f(*args, base) for f in (keep, head, pair)]
            for j, p in enumerate(plans):
                self.assertLessEqual(p.cost, base.cost)
                self.assertGreaterEqual(p.K, base.K)
                self.assertEqual(p, page.fixed(jobs, cap, p.order, d))
                if p != base:
                    changed[j] += 1
                    if j < 2:
                        self.assertLess(p.cost, base.cost)
                    if j == 1:
                        self.assertLess(
                            page.replay(jobs, cap, p.order, p.keep, d)[0],
                            page.replay(jobs, cap, base.order, base.keep, d)[0],
                        )
            with patch.object(page, "fixed", wraps=page.fixed) as count:
                self.assertEqual(solve(*args), min(plans[:2], key=lambda p: p.cost))
                self.assertLessEqual(count.call_count, 6 if base.cost else 1)
        self.assertTrue(all(changed), changed)

    def test_validation(self):
        for args in [((), 0, 1), (((1, 2, 0, 0),), 2, 1), ((), 1, 0)]:
            with self.assertRaises(ValueError):
                solve(*args)


if __name__ == "__main__":
    unittest.main()
