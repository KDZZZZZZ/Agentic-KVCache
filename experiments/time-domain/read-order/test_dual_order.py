"""Enumerate the defined neighborhoods without using insertion bounds."""

import random
import unittest
from itertools import permutations

from dual_order import Work, fixed_read, page, search_pass, solve


def one_edit(before, after):
    ids = set(before) | set(after)
    return before == after or any(
        tuple(x for x in before if x != j) == tuple(x for x in after if x != j)
        for j in ids
    )


def reference(jobs, m, d, seed, mode):
    ids = tuple(range(len(jobs)))
    source = tuple(i for i in seed.order if seed.keep[i] < jobs[i][0])
    orders = list(permutations(ids))
    mids = {seed.order}
    if mode != "dual":
        mids.update(p for p in orders if one_edit(seed.order, p))
    if mode != "recovery":
        for count in range(len(ids) + 1):
            for seq in permutations(ids, count):
                if any(jobs[i][0] > jobs[i][1] for i in ids if i not in seq):
                    continue
                if one_edit(source, seq):
                    q = fixed_read(jobs, m, seq, d)
                    mids.add(tuple(sorted(seed.order, key=q.starts.__getitem__)))
    return min(
        page.fixed(jobs, m, p, d).cost
        for p in orders
        if any(one_edit(mid, p) for mid in mids)
    )


class DualTests(unittest.TestCase):
    def test_complete_neighborhood(self):
        rng = random.Random(311245)
        for _ in range(35):
            cap = free = rng.randint(2, 6)
            jobs = []
            for i in range(4):
                size = rng.randint(1, cap)
                hot = rng.randint(0, min(size, free))
                jobs.append((size, hot, rng.randrange(16), rng.randrange(8)))
                free -= hot
            args = jobs, cap, rng.randint(1, 4)
            seed = page.fixed(jobs, cap, range(4), args[2])
            for mode in ("dual", "recovery", "union"):
                candidate = search_pass(*args, seed, Work(), mode=mode)
                self.assertEqual(candidate.cost, reference(*args, seed, mode))
                final, _ = solve(*args, seed=seed, mode=mode)
                self.assertLessEqual(final.cost, candidate.cost)
                self.assertEqual(final.cost, reference(*args, final, mode))

    def test_cross_a_strict_local_trap(self):
        jobs = [(1, 0, w, u) for w, u in ((1, 8), (9, 1), (3, 2), (7, 4))]
        seed = page.fixed(jobs, 1, range(4))
        plan, work = solve(jobs, 1, seed=seed)
        self.assertEqual((seed.cost, plan.cost), (18, 16))
        self.assertGreater(work.passes, 1)

    def test_invalid_mode_and_empty(self):
        self.assertEqual(solve([], 1)[0].cost, 0)
        with self.assertRaises(ValueError):
            solve([], 1, mode="unknown")


if __name__ == "__main__":
    unittest.main()
