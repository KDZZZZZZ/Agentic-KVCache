"""Reference recurrences, branch isolation and small counterexamples."""

import random
import unittest
from fractions import Fraction
from itertools import permutations

from time_solver import (
    METHODS,
    RETURN_METHODS,
    ReturnEvaluator,
    TimeEvaluator,
    page,
    solve_method,
    solve_time,
    solve_with_prefixes,
)
from oracle import oracle


def slow_suffix(state, kind):
    """Direct time-domain formulas with ordinary sorting and one slot per page."""
    p, r, t, events = state._optimistic_state()
    d = state.delta
    jobs = [j for i, j in enumerate(state.jobs) if state._pending[i]]
    if not jobs:
        return 0

    def h(z, extra):
        needed = max(0, z - state.capacity)
        free = sorted(f for f, n in events + extra for _ in range(n))
        assert needed <= len(free)
        clock = 0
        for at in free[:needed]:
            clock = max(clock, at) + d
        return clock

    v = [max(t, w, (p - r + n - hot) * d, h(p + n, [])) for n, hot, w, u in jobs]
    sizes = sorted(j[0] for j in jobs)
    missing = sorted(j[0] - j[1] for j in jobs)
    uses = sorted(j[3] for j in jobs)
    ell = [a + job[3] for a, job in zip(v, jobs)]
    if kind == "linear":
        rho = min(ell)
        ell = [
            max(a + uses[0], t + u, w + u, (p - r + n - hot) * d + u, rho)
            for a, (n, hot, w, u) in zip(v, jobs)
        ]
    identity = [(release, job[0]) for release, job in zip(ell, jobs)]
    rank: list[tuple[int | Fraction, int]] = []
    starts = []
    for k in range(len(jobs)):
        z = p + sum(sizes[: k + 1])
        bandwidth = (p - r + sum(missing[: k + 1])) * d
        start = max(sorted(v)[k], bandwidth, h(z, rank), h(z, identity))
        starts.append(start)
        g = max(start + uses[0], starts[0] + uses[k], sorted(ell)[k])
        rank.append((g, sizes[-1 - k]))
    return sum(starts) - sum(j[2] for j in jobs)


def reference_return(jobs, m, d, method):
    """Unpruned two-step tree, including forced moves and every due-order completion."""
    state = TimeEvaluator(jobs, m, d)
    due = sorted(range(len(jobs)), key=lambda i: jobs[i][2])
    best = page.fixed(jobs, m, due, d).cost
    if best == 0:
        return 0
    prefix: list[int] = []

    def expand(s, moves):
        if len(moves) == 2 or not any(s._pending):
            order = prefix + moves + [j for j in due if s._pending[j]]
            cost = page.fixed(jobs, m, order, d).cost
            bound = s.cost + slow_suffix(s, "full")
            yield moves[0], cost, bound
            return
        first = next(i for i in due if s._pending[i])
        for i in dict.fromkeys((*s.nominations(), first)):
            yield from expand(s.child(i), moves + [i])

    for _ in jobs:
        leaves = list(expand(state, []))
        best = min(best, min(x[1] for x in leaves))
        if method == "Return-Roll":
            selected = min(leaves, key=lambda x: x[1:])
        else:
            selected = min(leaves, key=lambda x: x[2])
        prefix.append(selected[0])
        state.commit(prefix[-1])
    return best if method == "Return-Guide" else state.cost


class SolverTests(unittest.TestCase):
    def test_independent_curves_and_siblings(self):
        rng = random.Random(815971)
        for _ in range(150):
            cap = free = rng.randint(1, 9)
            jobs = []
            for _ in range(rng.randint(2, 9)):
                n = rng.randint(1, cap)
                hot = rng.randint(0, min(n, free))
                free -= hot
                jobs.append((n, hot, Fraction(rng.randrange(21), 2), Fraction(rng.randrange(21), 3)))
            rng.shuffle(jobs)
            d = Fraction(rng.randint(1, 9), 2)
            state = TimeEvaluator(jobs, cap, d)
            for _ in jobs:
                for kind in ("linear", "full"):
                    self.assertEqual(state.lower_bound(kind), slow_suffix(state, kind))
                candidates = state.evaluate()
                self.assertEqual(state.choose("old", 1), state.choose_next(candidates))
                i = rng.choice(list(candidates))
                child = state.child(i)
                self.assertEqual(state.evaluate(), candidates)
                self.assertEqual(child.cost, candidates[i].cost)
                state = child
            self.assertEqual(state.lower_bound("full"), 0)
            # The historical one-step algorithm is still available as "old".
            # The revised Ours also compares the complete return-order plan.
            raw = solve_time(jobs, cap, d, kind="old")
            due = sorted(range(len(jobs)), key=lambda j: jobs[j][2])
            edd = page.fixed(jobs, cap, due, d)
            expected = edd if edd.cost < raw.cost else raw
            self.assertEqual(solve_with_prefixes(jobs, cap, d), expected)

    def test_original_three_job_witness(self):
        jobs = [(1, 0, 1, 3), (1, 0, 2, 1), (1, 0, 5, 1)]
        self.assertEqual(oracle(jobs, 1), 5)
        self.assertEqual(solve_time(jobs, 1, kind="old").cost, 6)
        self.assertEqual(solve_method("Ours", jobs, 1).cost, 5)
        for name in ("Time-Linear", "Time-Full", "Linear-2", "Full-2"):
            self.assertEqual(solve_method(name, jobs, 1).cost, 5)

    def test_chain_and_counterexample(self):
        for k in (1, 3):
            jobs = (
                [(1, 0, 1, 6)] * k + [(1, 0, 2, 1)] + [(1, 0, 3 + k * 7 + j * 2, 1) for j in range(4)]
            )
            self.assertEqual(oracle(jobs, 1), 6 if k == 1 else 31)
            self.assertEqual(solve_time(jobs, 1, kind="old").cost, 7 if k == 1 else 34)
            self.assertEqual(solve_method("Ours", jobs, 1).cost, 6 if k == 1 else 34)
            self.assertEqual(solve_method("Full-2", jobs, 1).cost, 6 if k == 1 else 34)
            for method in ("Return-Guide", "Return-Roll"):
                self.assertEqual(solve_method(method, jobs, 1).cost, 6 if k == 1 else 31)

    def test_return_guidance_against_unpruned_tree(self):
        rng = random.Random(125790)
        for _ in range(80):
            m = spare = rng.randint(1, 6)
            d = Fraction(rng.randint(1, 5), 2)
            jobs = []
            for _ in range(rng.randint(1, 7)):
                n = rng.randint(1, m)
                r = rng.randint(0, min(n, spare))
                spare -= r
                jobs.append((n, r, Fraction(rng.randrange(12), 2), rng.randrange(9)))
            costs = {}
            for method in RETURN_METHODS:
                plan = solve_method(method, jobs, m, d)
                self.assertEqual(plan.cost, reference_return(jobs, m, d, method))
                costs[method] = plan.cost
                state = ReturnEvaluator(jobs, m, d)
                for i in plan.order:
                    self.assertIn(i, state.nominations())
                    state.commit(i)
            due = sorted(range(len(jobs)), key=lambda i: jobs[i][2])
            edd = page.fixed(jobs, m, due, d).cost
            self.assertLessEqual(costs["Return-Guide"], min(edd, costs["Return-2"]))
            self.assertLessEqual(costs["Return-Roll"], edd)

    def test_earliest_return_expands_search(self):
        jobs = [(2, 2, 8, 6), (1, 0, 8, 7), (1, 0, 8, 4), (2, 0, 8, 18)]
        self.assertEqual(TimeEvaluator(jobs, 2, 8).nominations(), (2,))
        self.assertEqual(ReturnEvaluator(jobs, 2, 8).nominations(), (2, 0))
        self.assertEqual(solve_method("Full-2", jobs, 2, 8).cost, 78)
        plan = solve_method("Return-Guide", jobs, 2, 8)
        self.assertEqual(plan.order, (0, 2, 1, 3))
        self.assertEqual(plan.cost, oracle(jobs, 2, delta=8))

    def test_all_three_proposals_can_miss_a_hot_job(self):
        # Selecting the cold job first forces a trim and a reread of A.
        for count in (1, 2, 4, 20, 100):
            jobs = [(2, 2, 1, 2), (1, 0, 0, 1)] + [(1, 0, 5 + j, 1) for j in range(count)]
            self.assertEqual(ReturnEvaluator(jobs, 2).nominations(), (1,))
            self.assertEqual(page.fixed(jobs, 2, range(len(jobs))).cost, 4)
            if count <= 4:
                self.assertEqual(oracle(jobs, 2), 4)
            for method in RETURN_METHODS:
                self.assertEqual(solve_method(method, jobs, 2).cost, 3 + count)

    def test_two_step_score(self):
        jobs = [(2, 1, 2, 4), (3, 0, 4, 1), (1, 0, 1, 5), (1, 1, 1, 2)]
        root = TimeEvaluator(jobs, 3, 2)
        for kind in ("linear", "full"):
            values = []
            for i in root.nominations():
                for j in root.child(i).nominations():
                    leaf = root.child(i).child(j)
                    f = page.fixed([jobs[i], jobs[j]], 3, (0, 1), 2).cost
                    values.append(f + slow_suffix(leaf, kind))
            self.assertEqual(root.value(kind, 2), min(values))
            for p in permutations(range(4)):
                state = root
                for i in p:
                    state = state.child(i)
                    self.assertLessEqual(state.value(kind, 0), page.fixed(jobs, 3, p, 2).cost)

    def test_empty_zero_and_large_pages(self):
        size = 2**52
        for name in METHODS:
            self.assertEqual(solve_method(name, [], 1).cost, 0)
            self.assertEqual(solve_method(name, [(size, size, 0, 0)], size).cost, 0)
            p = solve_method(name, [(size, 0, 0, 1), (1, 0, 0, 0)], size)
            self.assertEqual(p.cost, size + 2)
        with self.assertRaises(ValueError):
            solve_time([], 1, depth=0)
        with self.assertRaises(ValueError):
            solve_time([], 1, kind="unknown")


if __name__ == "__main__":
    unittest.main()
