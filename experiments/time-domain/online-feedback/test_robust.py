"""Independent checks on exact retention, two-scenario guards and their limits."""

from math import inf
from pathlib import Path
from random import Random
import sys
import unittest

from due_short import accept, choose, decide, page, protected, solve, zero_cost
from due_exchange import choose as exchange
from risk_bounds import risk
from online_cut import solve as proposal
from check_policy import boundary_case, random_case

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import check_algorithm_index as index  # noqa: E402


class RobustTests(unittest.TestCase):
    def test_ordered_dominance_is_insufficient_for_immediate_use(self):
        jobs = ((1, 0, 0, 1), (1, 0, 3, 1), (1, 1, 5, 1))
        p = solve(jobs, 2, 1)
        new = protected(jobs, 2, 1, p)
        self.assertEqual((p.keep, new), ((0, 0, 1), (0, 0, 0)))
        self.assertEqual(protected(jobs, 2, 1, p, immediate=True), p.keep)
        lower = tuple((n, r, 0, u) for n, r, _, u in jobs)
        args = lower, 2, 1, p.order, p.keep, new
        self.assertEqual(risk(*args), 0)
        self.assertEqual(risk(*args, immediate=True), inf)
        for duration in (5, 20, 100):
            actual = ((1, 0, 0, duration), (1, 0, 3, duration), (1, 1, 5, 1))
            self.assertEqual(page.replay(actual, 2, p.order, p.keep)[0], 5)
            self.assertEqual(page.replay(actual, 2, p.order, new)[0], duration - 2)

    def test_two_return_scenarios_do_not_cover_the_box(self):
        jobs = (
            (6, 0, 26, 12),
            (4, 1, 34, 6),
            (5, 3, 4, 4),
            (2, 0, 37, 4),
            (2, 1, 0, 16),
        )
        a, b = solve(jobs, 8, 2), choose(jobs, 8, 2)
        self.assertEqual((a.cost, b.cost), (18, 16))
        self.assertEqual(exchange(jobs, 8, 2), b)
        self.assertEqual(tuple(zero_cost(jobs, 8, 2, p) for p in (a, b)), (92, 88))
        mixed = tuple(
            (n, r, w if i == 3 else 0, u) for i, (n, r, w, u) in enumerate(jobs)
        )
        costs = [page._at_k(mixed, 8, p.order, 2, p.K, p.L, p.U).cost for p in (a, b)]
        self.assertEqual(costs, [66, 68])

    def test_stress_rejects_nominal_improvement(self):
        jobs = (
            (9, 0, 9, 6),
            (1, 1, 45, 5),
            (14, 0, 2, 15),
            (13, 13, 0, 9),
            (7, 1, 0, 16),
            (11, 1, 21, 7),
        )
        a, b = solve(jobs, 16, 1), choose(jobs, 16, 1, stress=False)
        self.assertEqual((a.cost, b.cost), (100, 98))
        self.assertEqual(tuple(zero_cost(jobs, 16, 1, p) for p in (a, b)), (168, 169))
        self.assertEqual(choose(jobs, 16, 1), a)
        self.assertFalse(accept(jobs, 14, 1, a, b, stress=False))

    def test_return_guards_and_enumerated_thresholds(self):
        rng = Random(734621)
        moved = 0
        for t in range(750):
            rows, m, d = (random_case if t % 2 else boundary_case)(rng)
            jobs = tuple(
                (n, r, 0 if rng.random() < 0.35 else w, u) for n, r, w, u in rows
            )
            lower = tuple((n, r, 0, u) for n, r, w, u in jobs)
            p = solve(jobs, m, d)
            for name, full, immediate in (
                ("Robust-Open", False, False),
                ("Robust-Cut", True, False),
                ("Robust-Immediate", False, True),
            ):
                k = protected(jobs, m, d, p, full=full, immediate=immediate)
                moved += k != p.keep
                self.assertTrue(index.check_retention(name, jobs, m, d, p, k))
                self.assertEqual(risk(lower, m, d, p.order, p.keep, k), 0)
                if immediate:
                    self.assertEqual(
                        risk(lower, m, d, p.order, p.keep, k, immediate=True), 0
                    )
            b = choose(jobs, m, d)
            direct = exchange(jobs, m, d)
            self.assertLessEqual(direct.cost, p.cost)
            self.assertGreaterEqual(direct.K, p.K)
            self.assertLessEqual(
                sum(
                    direct.starts[i] - p.starts[i]
                    for i, j in enumerate(jobs)
                    if not j[2]
                ),
                0,
            )
            self.assertLessEqual(
                zero_cost(jobs, m, d, direct), zero_cost(jobs, m, d, p)
            )
            self.assertIn(b, (p, proposal(jobs, m, d)))
            self.assertLessEqual(b.cost, p.cost)
            self.assertGreaterEqual(b.K, p.K)
            self.assertTrue(
                all(
                    w or b.starts[i] <= p.starts[i]
                    for i, (_, _, w, _) in enumerate(jobs)
                )
            )
            out = decide(jobs, m, d, cut=True)
            self.assertEqual(out.order, b.order)
            self.assertTrue(
                index.check_retention("Due-Robust", jobs, m, d, b, out.keep)
            )
            self.assertLessEqual(zero_cost(jobs, m, d, b), zero_cost(jobs, m, d, p))
        self.assertGreater(moved, 0)

    def test_empty_input(self):
        self.assertEqual(decide([], 1, 1, cut=True).order, ())


if __name__ == "__main__":
    unittest.main()
