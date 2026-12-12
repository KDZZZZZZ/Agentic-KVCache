"""Check exact and interrupted free-order search with independent page-level optima."""

import random
import unittest
from fractions import Fraction
from itertools import permutations, product

from certified_solver import (
    TimeEvaluator,
    _bound,
    _dominates,
    _project,
    optimize,
    page,
)
from check_policy import boundary_case, random_case, slow_child
from oracle import oracle


class CertifiedSearchTests(unittest.TestCase):
    def check_search(self, jobs, m, d, optimum, order=None, budgets=(0, 1, 4, None)):
        initial = slow_child(jobs, m, d, order)[0] if order is not None else None
        for budget in budgets:
            with self.subTest(jobs=jobs, m=m, d=d, order=order, budget=budget):
                result = optimize(jobs, m, d, order=order, max_expansions=budget)
                plan = result.plan
                self.assertLessEqual(result.lower, optimum)
                self.assertLessEqual(optimum, plan.cost)
                self.assertEqual(result.optimal, result.lower == plan.cost)
                self.assertGreaterEqual(result.expanded, 0)
                if budget is None:
                    self.assertTrue(result.optimal)
                else:
                    self.assertLessEqual(result.expanded, budget)
                if initial is not None:
                    self.assertLessEqual(plan.cost, initial)
                self.assertEqual(plan, page.fixed(jobs, m, plan.order, d))
                self.assertEqual(plan.cost, slow_child(jobs, m, d, plan.order)[0])

    def test_small_grid_against_arbitrary_page_interleavings(self):
        # Repetition includes identical jobs, simultaneous starts and zero holds.
        choices = [(1, 0, 0, 0), (1, 1, 1, 3), (2, 0, 2, 1), (2, 1, 5, 0)]
        for jobs in product(choices, repeat=3):
            if sum(j[1] for j in jobs) > 2:
                continue
            for d in (1, 3):
                opt = oracle(jobs, 2, delta=d)
                self.check_search(jobs, 2, d, opt, (2, 1, 0), budgets=(1, None))

    def test_empty_and_zero_wait(self):
        for jobs in ([], [(1, 1, 0, 0)], [(1, 1, 0, 0), (2, 0, 2, 0)]):
            self.check_search(jobs, 2, 1, 0)

    def test_exhaustive_retention_and_permutations(self):
        rng = random.Random(38012)
        for make in (random_case, boundary_case):
            for _ in range(30):
                jobs, m, d = make(rng)
                jobs = jobs[:6]
                order = tuple(range(len(jobs)))
                opt = min(slow_child(jobs, m, d, p)[0] for p in permutations(order))
                self.check_search(jobs, m, d, opt, order)

    def test_fractional_timing(self):
        # Preserve independent integer oracle answers by a common clock scaling.
        jobs = [(1, 0, 5, 1), (1, 0, 10, 1), (1, 1, 11, 1), (2, 0, 0, 10)]
        opt = oracle(jobs, 2, delta=5)
        scaled = [(n, r, Fraction(w, 7), Fraction(u, 7)) for n, r, w, u in jobs]
        self.check_search(scaled, 2, Fraction(5, 7), Fraction(opt, 7), (0, 1, 2, 3))

    def test_one_tick_improvement_beyond_float_precision(self):
        # Both orders finish at 2*m-1. Only the first start differs, by one tick.
        m = 2**54
        jobs = [(m, 0, 0, 0), (m - 1, 0, 0, 0)]
        result = optimize(jobs, m, order=(0, 1))
        self.assertTrue(result.optimal)
        self.assertEqual(result.plan.order, (1, 0))
        self.assertEqual(result.plan.cost, 3 * m - 2)
        self.assertEqual(result.lower, result.plan.cost)

    def test_prefix_cost_and_last_start_alone_do_not_dominate(self):
        jobs = [(2, 1, 8, 14), (2, 1, 9, 4), (1, 0, 5, 0), (1, 0, 3, 16)]
        # The cheaper, earlier prefix leaves a long hold blocking the last job.
        a, b = (2, 1, 3), (3, 2, 1)
        self.assertEqual(slow_child(jobs, 2, 3, a), (13, 16))
        self.assertEqual(slow_child(jobs, 2, 3, b), (14, 22))
        self.assertEqual(slow_child(jobs, 2, 3, a + (0,))[0], 40)
        self.assertEqual(slow_child(jobs, 2, 3, b + (0,))[0], 38)
        self.assertEqual(oracle(jobs, 2, delta=3), 38)
        self.check_search(jobs, 2, 3, 38, a + (0,))

    def test_can_delay_first_start_to_escape_local_optimum(self):
        jobs = [(1, 0, w, u) for w, u in ((1, 8), (9, 1), (3, 2), (7, 4))]
        seed = (0, 1, 2, 3)
        self.assertEqual(slow_child(jobs, 1, 1, seed)[0], 18)
        self.assertEqual(oracle(jobs, 1), 16)
        self.check_search(jobs, 1, 1, 16, seed, budgets=(*range(10), None))

    def test_hot_job_excluded_by_all_three_heuristic_nominations(self):
        jobs = [(2, 2, 1, 2), (1, 0, 0, 1)] + [(1, 0, 5 + j, 1) for j in range(4)]
        self.assertEqual(oracle(jobs, 2), 4)
        self.check_search(jobs, 2, 1, 4, (1, 0, 2, 3, 4, 5))

    def test_projection_closes_nonzero_gap_before_expansion(self):
        # Case 44, fresh900. The only two possible beneficiaries are 5 and 2.
        jobs = [
            (3, 0, 388, 40),
            (1, 0, 349, 14),
            (5, 2, 207, 25),
            (7, 7, 288, 22),
            (6, 0, 95, 107),
            (7, 0, 347, 124),
        ]
        for mode, lb in ((False, 49), (True, 103), ("split", 103)):
            result = optimize(
                jobs,
                9,
                9,
                order=(4, 2, 3, 1, 0, 5),
                max_expansions=0,
                conditioned=mode,
                refine=False,
            )
            self.assertEqual((result.lower, result.plan.cost), (lb, 103))

    def test_all_prefix_bounds_and_every_projected_first_move(self):
        rng = random.Random(613022)
        for case in range(24):
            jobs, m, d = boundary_case(rng) if case % 2 else random_case(rng)
            jobs = jobs[:5]
            order = tuple(range(len(jobs)))
            best: dict[tuple[int, ...], int] = {}
            for p in permutations(order):
                value = slow_child(jobs, m, d, p)[0]
                for size in range(len(jobs) + 1):
                    key = p[:size]
                    best[key] = min(best.get(key, value), value)
            states: dict[tuple[int, ...], TimeEvaluator] = {
                (): TimeEvaluator(jobs, m, d)
            }
            equivalent: dict[tuple, list] = {}
            for p in sorted(best, key=len):
                if p:
                    states[p] = states[p[:-1]].child(p[-1])
                state = states[p]
                self.assertLessEqual(_bound(state, state.evaluate()), best[p])
                bucket = equivalent.setdefault((tuple(sorted(p)), state.C), [])
                for q in bucket:
                    if _dominates(states[q], state, sum(x[1] for x in jobs)):
                        self.assertLessEqual(best[q], best[p])
                bucket.append(p)
            root = states[()]
            seed = page.fixed(jobs, m, order, d)
            first, _ = _project(root, seed, _bound(root, root.evaluate()))
            for i, lower in enumerate(first):
                self.assertLessEqual(lower, best[(i,)])
            for mode in (True, False, "split"):
                for budget in (0, 2, None):
                    solved = optimize(
                        jobs,
                        m,
                        d,
                        order=order,
                        max_expansions=budget,
                        conditioned=mode,
                        refine=False,
                    )
                    self.assertLessEqual(solved.lower, best[()])
                    self.assertLessEqual(best[()], solved.plan.cost)
                    if budget is None:
                        self.assertTrue(solved.optimal)

    def test_reject_invalid_budgets_and_modes(self):
        for budget in (-1, 2.5, True):
            with self.assertRaises(ValueError):
                optimize([], 1, max_expansions=budget)
        with self.assertRaises(ValueError):
            optimize([], 1, conditioned="unknown")


if __name__ == "__main__":
    unittest.main()
