"""Regression cases for exact window comparisons and bounded prefix search."""

import random
import unittest
from fractions import Fraction
from itertools import permutations
from unittest.mock import patch

from search import METHODS, page, repair, solve
from check_policy import random_case, slow_child
from oracle import oracle


class SearchTests(unittest.TestCase):
    def test_zero_and_fractions(self):
        for name in METHODS:
            self.assertEqual(solve(name, [], 1).cost, 0)
            self.assertEqual(solve(name, [(2, 2, 1, 1)], 2).cost, 0)
            jobs = [(1, 0, Fraction(w, 2), Fraction(u, 2)) for w, u in ((1, 7), (4, 1), (2, 5))]
            p = solve(name, jobs, 1, Fraction(1, 2))
            self.assertEqual(p.cost, Fraction(13 if name.endswith("-W3") else 14, 2))

    def test_complete_order_against_independent_scores(self):
        rng = random.Random(21084)
        for _ in range(80):
            jobs, m, d = random_case(rng)
            original = solve("Return-2", jobs, m, d)
            order = original.order
            for k in range(len(order) - 2):
                window = order[k : k + 3]
                neighbors = [order[:k] + piece + order[k + 3 :] for piece in permutations(window)]
                order = min(neighbors, key=lambda q: slow_child(jobs, m, d, q)[0])
                if k == 0:
                    with patch.object(page, "fixed", wraps=page.fixed) as calls:
                        head = repair(jobs, m, d, original, head_only=True)
                    self.assertEqual(head.order, order)
                    self.assertEqual(head.order[3:], original.order[3:])
                    self.assertLessEqual(calls.call_count, 5)
            with patch.object(page, "fixed", wraps=page.fixed) as calls:
                p = repair(jobs, m, d, original)
            self.assertEqual(p.order, order)
            self.assertLessEqual(p.cost, original.cost)
            self.assertLessEqual(calls.call_count, 5 * (len(jobs) - 2))

    def test_two_job_case_and_no_change_on_ties(self):
        jobs = [(2, 2, 1, 2), (1, 0, 0, 1)]
        for order in permutations(range(2)):
            p = page.fixed(jobs, 2, order)
            self.assertEqual(repair(jobs, 2, 1, p).cost, oracle(jobs, 2))
        jobs = [(1, 0, 0, 1)] * 4
        plan = page.fixed(jobs, 1, (2, 0, 3, 1))
        self.assertEqual(repair(jobs, 1, 1, plan), plan)

    def test_two_chains(self):
        for count in (4, 20, 100):
            cold = [(1, 0, 1, 6)] * 3 + [(1, 0, 2, 1)] + [(1, 0, 24 + 2 * k, 1) for k in range(count)]
            hot = [(2, 2, 1, 2), (1, 0, 0, 1)] + [(1, 0, 5 + k, 1) for k in range(count)]
            self.assertEqual(solve("Return-2", cold, 1).cost, 30 + count)
            self.assertEqual(solve("Return-2", hot, 2).cost, 3 + count)
            for name in METHODS:
                self.assertEqual(solve(name, cold, 1).cost, 31)
                self.assertEqual(solve(name, hot, 2).cost, 3 + count if name == "Beam-2" else 4)

    def test_strict_local_trap(self):
        jobs = [(1, 0, w, u) for w, u in ((1, 8), (9, 1), (3, 2), (7, 4))]
        p = solve("Return-2", jobs, 1)
        self.assertEqual((p.order, p.cost), ((0, 1, 2, 3), 18))
        self.assertEqual(oracle(jobs, 1), 16)
        self.assertEqual(page.fixed(jobs, 1, (2, 3, 1, 0)).cost, 16)
        adj = set()
        for i in range(4):
            for j in range(4):
                q = list(p.order)
                q.insert(j, q.pop(i))
                adj.add(tuple(q))
                q = list(p.order)
                q[i], q[j] = q[j], q[i]
                adj.add(tuple(q))
        adj.remove(p.order)
        self.assertEqual(len(adj), 12)
        self.assertEqual(min(page.fixed(jobs, 1, q).cost for q in adj), 19)
        for name in METHODS:
            self.assertEqual(solve(name, jobs, 1).cost, 18)


if __name__ == "__main__":
    unittest.main()
