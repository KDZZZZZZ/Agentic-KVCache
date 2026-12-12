"""Regression checks against the untouched CPU comparison driver."""

import random
import unittest
from unittest.mock import patch

import methods
import collect
import page
import simulator


def cases():
    # Include a zero-cost case that activates the JIT0 read gates.
    yield [(2, 0, 20, 1), (3, 1, 30, 2)], 5, 2
    # MDD's ordered wait is 402 here, compared with 423 for Ours.
    yield [(10, 0, 5, 26), (12, 0, 21, 24), (15, 0, 10, 14),
           (14, 0, 19, 18), (11, 0, 30, 13), (1, 0, 8, 10)], 15, 2
    rng = random.Random(601)
    for _ in range(40):
        capacity = rng.randint(3, 15)
        free = capacity
        jobs = []
        for _ in range(rng.randint(2, 7)):
            n = rng.randint(1, capacity)
            r = rng.randint(0, min(n, free))
            free -= r
            jobs.append((n, r, rng.randint(0, 30), rng.randint(0, 20)))
        rng.shuffle(jobs)
        yield jobs, capacity, rng.randint(1, 5)


class MethodTests(unittest.TestCase):
    def test_original_decisions(self):
        # Intercept the frozen driver's simulator call to compare the complete
        # planner response, even when two different choices replay identically.
        for jobs, capacity, delta in cases():
            def capture(sessions, cap, d, *, policy, **options):
                decision = simulator.decide(policy, jobs, cap, d)
                return dict(events=[], peak_pages=0, recoveries=0, result=(policy, decision))

            with patch.object(simulator, "simulate", capture):
                for name in collect.ALL:
                    with self.subTest(name=name, jobs=jobs):
                        meta = dict(capacity_pages=capacity, page_us=delta)
                        expected = collect.run_one(name, [], meta)["result"]
                        actual = methods.policy(name), methods.decide(name, jobs, capacity, delta)
                        self.assertEqual(expected, actual)

    def test_guard(self):
        winners = set()
        for jobs, capacity, delta in cases():
            def plan(name):
                decision = methods.decide(name, jobs, capacity, delta)
                result = page.fixed(jobs, capacity, decision.order, delta)
                self.assertEqual(decision.keep, result.keep)
                self.assertEqual(decision.delay, (0,) * len(jobs))
                return result

            ours, mdd, edd = map(plan, ("Ours", "MDD-Exact", "EDD-Exact"))
            guarded = plan("MDD-Guard")
            self.assertEqual(guarded, min((ours, mdd, edd), key=lambda p: p.cost))
            winners.add(ours.cost > mdd.cost)
        self.assertEqual(winners, {False, True})

    def test_sources(self):
        self.assertEqual(len(methods.NAMES), len(set(methods.NAMES)))
        self.assertIn(methods.TD / "refinement" / "search.py", methods.sources("Return-W3"))
        for name in methods.NAMES:
            paths = methods.sources(name)
            self.assertTrue(all(p.is_absolute() and p.is_file() for p in paths))
            if name in collect.BASES:
                self.assertFalse(any(methods.TD in p.parents for p in paths))
        with self.assertRaises(ValueError):
            methods.policy("unknown")


if __name__ == "__main__":
    unittest.main()
