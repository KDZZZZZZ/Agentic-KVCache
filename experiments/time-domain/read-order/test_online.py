"""Online equivalence, crossing fallback, retention, and replay invariants."""

import random
import unittest
from fractions import Fraction
from unittest.mock import patch

import lazy_prefix as lazy
from check_endpoints import old_bound, verify
from endpoint_suffix import (
    PrefixEvaluator,
    _indices,
    front,
    lower,
    merged_bound,
    path,
    track_bound,
)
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
        scales: tuple[int | Fraction, ...] = (1, Fraction(2, 3), Fraction(1, 5))
        scale = scales[t % 3]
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
            plans = [f(jobs, cap, d, base) for f in (keep, head, pair)]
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

    def test_second_track_is_necessary(self):
        jobs = [(3, 2, 132, 2), (1, 0, 72, 3), (9, 4, 136, 14), (8, 0, 64, 2)]
        state = PrefixEvaluator(jobs, 9, 8)
        for i in (3, 1, 0):
            state.commit(i)
        indices, due, hot = _indices(jobs, 8)
        self.assertEqual(state.C, 0)
        self.assertEqual(old_bound(state, indices), 26)
        self.assertEqual(merged_bound(state, indices, due, hot), 26)
        self.assertEqual(track_bound(state, 0, state._tracks[0], indices, due), 32)
        self.assertEqual(lower(state, indices, due, hot), 28)
        self.assertEqual(page.fixed(jobs, 9, (3, 1, 0, 2), 8).cost, 28)
        self.assertGreater(verify(jobs, 9, 8)["second_wins"], 0)

    def test_tighter_scores_can_win_or_lose(self):
        cases = [
            (
                [
                    (1, 0, 28, 8),
                    (1, 0, 16, 5),
                    (1, 1, 24, 13),
                    (1, 0, 8, 6),
                    (1, 1, 34, 30),
                    (1, 0, 29, 3),
                ],
                2,
                8,
                (35, 34, 34),
            ),
            (
                [
                    (1, 0, 5, 2),
                    (1, 0, 3, 1),
                    (2, 1, 10, 9),
                    (3, 2, 9, 4),
                    (2, 0, 7, 6),
                    (2, 0, 26, 11),
                ],
                3,
                3,
                (57, 59, 57),
            ),
        ]
        for jobs, cap, d, expect in cases:
            args = jobs, cap, d
            self.assertEqual(
                (
                    path(*args, bound=merged_bound).cost,
                    path(*args).cost,
                    page.exact(*args).cost,
                ),
                expect,
            )

    def test_online_path_guards(self):
        changed = 0
        for args in snapshots(420):
            jobs, m, d = args
            seed = lazy.solve(*args)
            proposal = front(*args)
            for p in (path(*args), path(*args, bound=merged_bound), proposal):
                self.assertEqual(p, page.fixed(jobs, m, p.order, d))
                self.assertTrue(p == seed or p.cost < seed.cost)
            p = proposal
            if p == seed:
                continue
            changed += 1
            self.assertGreaterEqual(p.K, seed.K)
            self.assertTrue(
                all(x <= y for x, y in zip(sorted(p.starts), sorted(seed.starts)))
            )
            self.assertLess(
                page.replay(jobs, m, p.order, p.keep, d)[0],
                page.replay(jobs, m, seed.order, seed.keep, d)[0],
            )
        self.assertGreater(changed, 0)


if __name__ == "__main__":
    unittest.main()
