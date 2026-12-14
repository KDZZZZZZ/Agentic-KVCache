"""Direct comparisons with the literal rolling rule, RF v1 and the exact cut."""

from collections import Counter
from random import Random
import unittest

from evaluate import candidate, w

rf = candidate()


def reference(jobs, d):
    left = set(range(len(jobs)))
    clock = 0
    order = []
    while left:
        misses = [i for i in left if jobs[i][0] > jobs[i][1]]
        if not misses:
            break

        def priority(i):
            n, r, due, _ = jobs[i]
            return max(due, clock + (n - r) * d), n - r, n, i

        h = min(misses, key=priority)
        clock = priority(h)[0]
        before = sorted(
            (i for i in left if jobs[i][0] == jobs[i][1] and jobs[i][2] <= clock),
            key=lambda i: (jobs[i][2], i),
        )
        order.extend(before)
        order.append(h)
        left.difference_update(before)
        left.remove(h)
    return tuple(order + sorted(left, key=lambda i: (jobs[i][2], i)))


class FrontierCutTest(unittest.TestCase):
    def test_hot_job_between_reads(self):
        jobs = ((18, 0, 0, 1), (6, 6, 20, 1), (32, 0, 0, 1))
        p, branch = rf.choose(jobs, 60, 1)
        self.assertEqual(branch, "rolling")
        self.assertEqual(p.order, (0, 1, 2))
        self.assertEqual(p.keep, (0, 6, 0))

    def test_both_guards(self):
        for jobs, cap, reason in [
            ([(20, 0, 0, 30)], 20, "hold_guard"),
            ([(20, 0, 0, 1), (10, 10, 2, 2)], 24, "slot_guard"),
        ]:
            p, b = rf.choose(jobs, cap, 1)
            self.assertEqual(b, reason)
            self.assertEqual(p, w.rf.original.decide(jobs, cap, 1))

    def test_projection_at_most_16_has_identical_plan(self):
        rng = Random(10031)
        for _ in range(500):
            jobs = []
            for i in range(rng.randint(1, 12)):
                n = rng.randint(1, 128)
                jobs.append(
                    (
                        n,
                        n - rng.randint(0, min(n, 16)),
                        rng.randint(0, 100),
                        rng.randint(0, 120),
                    )
                )
            cap = max(
                sum(r for _, r, _, _ in jobs), max(n for n, _, _, _ in jobs)
            ) + rng.randrange(50)
            self.assertEqual(
                rf.decide(jobs, cap, 7), w.rf.original.decide(jobs, cap, 7)
            )

    def test_heap_matches_scan_and_cut_is_feasible(self):
        rng = Random(4711)
        branches: Counter[str] = Counter()
        for _ in range(4000):
            jobs = []
            d = rng.randint(1, 10)
            for _ in range(rng.randint(1, 16)):
                n = rng.randint(1, 70)
                r = rng.choice((0, rng.randint(0, n), n))
                jobs.append(
                    (
                        n,
                        r,
                        rng.choice((0, 100, 105, rng.randint(0, 1000))),
                        rng.randrange(600),
                    )
                )
            cap = max(sum(j[1] for j in jobs), max(j[0] for j in jobs)) + rng.randrange(
                80
            )
            self.assertEqual(rf.rolling_order(jobs, d), reference(jobs, d))
            p, b = rf.choose(jobs, cap, d)
            branches[b] += 1
            if b == "rolling":
                self.assertEqual(p.order, reference(jobs, d))
                self.assertEqual(p.keep, rf.page.fixed(jobs, cap, p.order, d).keep)
                h = next(i for i in p.order if jobs[i][0] > jobs[i][1])
                x = jobs[h][0] - jobs[h][1]
                self.assertLessEqual(sum(p.keep) + x, cap)
                self.assertTrue(
                    all(
                        p.keep[i] == jobs[i][1] for i in p.order[: p.order.index(h) + 1]
                    )
                )
                self.assertEqual(
                    max(jobs[h][2], x * d),
                    min(max(t, (n - r) * d) for n, r, t, u in jobs if n > r),
                )
            else:
                self.assertEqual(p, w.rf.original.decide(jobs, cap, d))
        self.assertEqual(
            set(branches), {"rolling", "slot_guard", "original", "hold_guard"}
        )
