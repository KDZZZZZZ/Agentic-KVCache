"""Differential tests against the unchanged P1 policies, without a GPU."""
from pathlib import Path
from random import Random
import shutil
from tempfile import TemporaryDirectory
import unittest

import methods
from p3b_scale.demand import rust_planner


@unittest.skipUnless(shutil.which("rustc"), "requires rustc")
class RustPlannerTest(unittest.TestCase):
    planner: rust_planner._Planner

    @classmethod
    def setUpClass(cls):
        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.planner = rust_planner.load(rust_planner.build(Path(directory.name)))
        cls.addClassCleanup(cls.planner.close)

    def compare(self, jobs, capacity, delta):
        for policy in ("Ours", "MDD-Base"):
            with self.subTest(policy=policy, jobs=jobs, capacity=capacity, delta=delta):
                expected = methods.decide(policy, jobs, capacity, delta)
                actual = self.planner(policy, jobs, capacity, delta)
                self.assertEqual(expected.order, actual.order)
                self.assertEqual(expected.keep, actual.keep)
                self.assertEqual(expected.delay, actual.delay)

    def test_ties_and_boundaries(self):
        self.compare([], 1, 1)
        self.compare([(1, 1, 0, 0)], 1, 1)
        self.compare([(3, 0, 0, 0)] * 20, 3, 1)
        self.compare([(3, 3, 0, 0), (2, 2, 0, 0), (1, 1, 0, 0)], 6, 1)
        self.compare([(2, 0, 20, 1), (1, 0, 20, 0)], 3, 2)  # Zero-cost EDD shortcut.
        self.compare([(9, 7, 8, 9), (2, 1, 3, 5), (7, 1, 15, 13), (4, 0, 10, 0)], 9, 4)  # 97 vs 97.
        self.compare([(3, 2, 6, 15), (5, 2, 14, 8), (3, 0, 7, 8), (2, 0, 4, 7)], 5, 2)  # EDD wins.
        limit = 2**40
        self.compare([(limit, 0, limit, limit), (limit, 1, 0, 0)], limit, limit)

    def test_seeded_snapshots(self):
        rng = Random(20261212)
        for index in range(240):
            free = cap = rng.randint(1, 40)
            delta = rng.choice((1, 2, 11_336))
            jobs = []
            for _ in range(rng.randint(1, 16)):
                size = rng.randint(1, cap)
                hot = rng.randint(0, min(size, free))
                free -= hot
                due = 0 if index % 3 == 0 else rng.randrange(2 * cap * delta)
                use = 3_624_543 if index % 2 else rng.randrange(4 * cap * delta)
                jobs.append((size, hot, due, use))
            self.compare(jobs, cap, delta)

    def test_reject_invalid_inputs(self):
        for policy in ("Ours", "MDD-Base"):
            for jobs, cap, delta in [
                ([(1, 1, 0, 0)] * 2, 1, 1), ([(0, 0, 0, 0)], 1, 1), ([(1, 2, 0, 0)], 2, 1),
                ([(1, 0, -1, 0)], 1, 1), ([(1, 0, 1, -1)], 1, 1), ([(2, 0, 1, 0)], 1, 1),
                ([(1, 0, True, 0)], 1, 1), ([(1, 0, 0.0, 0)], 1, 1), ([(1, 0, 0)], 1, 1),
                ([(1, 0, 2**40 + 1, 0)], 1, 1), ([], 0, 1), ([], 1, 0), ([], 1, 2**40 + 1),
                ([(1, 0, 0, 0)] * 65_537, 1, 1),
            ]:
                with self.assertRaises(ValueError):
                    self.planner(policy, jobs, cap, delta)
        with self.assertRaises(ValueError):
            self.planner("A", [], 1, 1)
