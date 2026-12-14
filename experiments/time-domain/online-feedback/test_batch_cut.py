"""Verify the actual protected vector, not just the order passed to page.fixed."""

from fractions import Fraction
from random import Random
import sys
import unittest
from pathlib import Path

from batch_cut import decide, recut, solve
from reserve import reserve
from lazy_prefix import page
from check_policy import boundary_case, random_case

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import check_algorithm_index as index  # noqa: E402


class BatchCutTests(unittest.TestCase):
    def test_interval_and_largest_step(self):
        rng = Random(28569)
        changed = guarded = 0
        for t in range(1250):
            jobs, cap, d = (random_case if t % 2 else boundary_case)(rng)
            jobs = [(n, r, 0 if rng.random() < 0.35 else w, u) for n, r, w, u in jobs]
            if t % 7 == 1:
                d = Fraction(d, 3)
            seed = solve(jobs, cap, d)
            for batch in (1, 3, 16):
                keep = recut(jobs, seed, batch)
                unlocked = recut(jobs, seed, batch, preserve_due=False)
                changed += keep != seed.keep
                guarded += unlocked != keep
                self.assertLessEqual(sum(unlocked), sum(keep))
                self.assertLessEqual(sum(keep), seed.K)
                self.assertLess(seed.K - sum(keep), batch)
                self.assertTrue(
                    all(
                        k == old
                        for k, old, job in zip(keep, seed.keep, jobs)
                        if not job[2]
                    )
                )
                if batch == 16:
                    for name, vector in (
                        ("Batch-Cut", keep),
                        ("Batch-Unlocked", unlocked),
                        ("Batch-Reserve", reserve(jobs, seed)),
                        ("Batch-Full", reserve(jobs, seed, require_wait=False)),
                    ):
                        self.assertTrue(
                            index.check_retention(name, jobs, cap, d, seed, vector)
                        )
                if seed.L >= seed.U or all(n == r for n, r, _, _ in jobs):
                    self.assertEqual(seed.keep, keep)
                    continue
                for k in range(max(0, seed.K - batch + 1), seed.K + 1):
                    p = page._at_k(jobs, cap, seed.order, d, k, seed.L, seed.U)
                    if p is None or p.starts != seed.starts:
                        continue
                    self.assertGreaterEqual(k, sum(unlocked))
                    if all(
                        p.keep[i] == seed.keep[i]
                        for i, j in enumerate(jobs)
                        if not j[2]
                    ):
                        self.assertGreaterEqual(k, sum(keep))
                for vector in (keep, unlocked):
                    p = page._at_k(
                        jobs, cap, seed.order, d, sum(vector), seed.L, seed.U
                    )
                    self.assertEqual(
                        (p.keep, p.starts, p.cost), (vector, seed.starts, seed.cost)
                    )
        self.assertGreater(changed, 0)
        self.assertGreater(guarded, 0)

    def test_due_barrier_can_be_inside_the_interval(self):
        jobs = [(1, 1, 0, 1), (4, 4, 8, 2), (1, 0, 9, 2)]
        p = solve(jobs, 7, 1)
        self.assertEqual(p.keep, (1, 4, 0))
        self.assertEqual(recut(jobs, p, 3), (1, 2, 0))
        self.assertEqual(recut(jobs, p, 16), (1, 0, 0))
        self.assertEqual(decide(jobs, 7, 1, 1).keep, p.keep)
        self.assertFalse(index.check_retention("Batch-Cut", jobs, 7, 1, p, (0, 1, 0)))
        self.assertFalse(index.check_retention("Ours", jobs, 7, 1, p, (1, 0, 0)))
        self.assertEqual(reserve(jobs, p), p.keep)
        self.assertEqual(reserve(jobs, p, require_wait=False), (1, 0, 0))

    def test_existing_victims_block_changes(self):
        jobs = [
            (1, 0, 146, 19),
            (5, 0, 47, 51),
            (5, 2, 130, 11),
            (3, 0, 129, 8),
            (2, 2, 8, 13),
        ]
        p = solve(jobs, 5, 6)
        self.assertGreater(p.cost, 0)
        self.assertNotEqual(recut(jobs, p), p.keep)
        self.assertEqual(reserve(jobs, p), p.keep)
        self.assertEqual(reserve(jobs, p, require_wait=False), p.keep)

    def test_ordered_equality_does_not_imply_immediate_equality(self):
        jobs = [(1, 1, 1, 6), (4, 0, 0, 1), (2, 2, 2, 1), (1, 1, 0, 1)]
        p = solve(jobs, 4, 1)
        trial = decide(jobs, 4, 1)
        self.assertEqual((p.L, p.U, p.cost), (2, 4, 10))
        self.assertEqual(trial.keep, (0, 0, 1, 1))
        self.assertEqual(reserve(jobs, p), trial.keep)
        self.assertEqual(page.replay(jobs, 4, p.order, p.keep, 1)[0], 8)
        self.assertEqual(page.replay(jobs, 4, trial.order, trial.keep, 1)[0], 10)

    def test_invalid_batch_and_empty(self):
        self.assertEqual(decide([], 1, 1).keep, ())
        for batch in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                decide([], 1, 1, batch)


if __name__ == "__main__":
    unittest.main()
