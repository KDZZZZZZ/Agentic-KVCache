"""Exchange lemma at fixed K, plugin checks, and the partial-coverage counterexample."""

from random import Random
import unittest

from tie_release import choose as release
from tie_adjacent import choose as adjacent, page, solve
from check_policy import boundary_case, random_case


class TieTests(unittest.TestCase):
    def test_fixed_k_dominance(self):
        rng = Random(986751)
        checked = strict = immediate = 0
        for _ in range(3000):
            size = rng.randint(2, 8)
            h = rng.randrange(size - 1)
            g = h + 1
            n = rng.randint(1, 8)
            big = rng.randint(n, 11)
            missing = rng.randint(1, n)
            gap, use = rng.randrange(15), rng.randrange(20)
            jobs = []
            for i in range(size):
                pages = rng.randint(1, 10)
                jobs.append(
                    (
                        pages,
                        rng.randrange(pages + 1),
                        rng.randrange(20),
                        rng.randrange(20),
                    )
                )
            jobs[h] = (n, n - missing, gap, use)
            jobs[g] = (big, big - rng.randint(1, missing), rng.randint(0, gap), use)
            hot = sum(j[1] for j in jobs)
            cap = max(hot, max(j[0] for j in jobs)) + rng.randrange(5)
            delta = rng.randint(1, 4)
            k = rng.randint(0, hot)
            available = max(0, k - sum(j[1] for j in jobs[:h]))
            if big - min(available, jobs[g][1]) > n - min(available, jobs[h][1]):
                continue
            old = tuple(range(size))
            new = old[:h] + (g, h) + old[g + 1 :]
            a, b = (
                page._at_k(jobs, cap, order, delta, k, 0, hot) for order in (old, new)
            )
            if a is None:
                continue
            self.assertIsNotNone(b)
            self.assertTrue(all(b.starts[j] <= a.starts[i] for i, j in zip(old, new)))
            self.assertEqual(sum(b.keep), k)
            self.assertLessEqual(page.fixed(jobs, cap, new, delta).cost, a.cost)
            first, second = (
                page.replay(jobs, cap, p.order, p.keep, delta) for p in (a, b)
            )
            self.assertLessEqual(second[0], first[0])
            for i in range(size):
                if i not in (h, g):
                    self.assertLessEqual(second[1][i], first[1][i])
            before, after = (sorted(x[1][h : g + 1]) for x in (first, second))
            self.assertTrue(all(y <= x for x, y in zip(before, after)))
            checked += 1
            strict += b.cost < a.cost
            immediate += second[0] < first[0]
        self.assertGreater(checked, 900)
        self.assertGreater(min(strict, immediate), 50)

    def test_partial_coverage_does_not_suffice(self):
        jobs = ((1, 0, 0, 3), (2, 1, 0, 1), (4, 3, 0, 1))
        before, after = (
            page.fixed(jobs, 4, order, 1) for order in ((0, 1, 2), (0, 2, 1))
        )
        self.assertEqual(before.keep, (0, 1, 1))
        self.assertEqual((before.cost, after.cost), (9, 14))

    def test_online_rules(self):
        rng = Random(639151)
        changes = [0, 0]
        for case in range(800):
            rows, m, d = (boundary_case if case % 2 else random_case)(rng)
            jobs = tuple(
                (n, r, 0 if rng.random() < 0.8 else w, 3) for n, r, w, _ in rows
            )
            base = solve(jobs, m, d)
            for idx, method in enumerate((release, adjacent)):
                plan = method(jobs, m, d)
                self.assertLessEqual(plan.cost, base.cost)
                self.assertGreaterEqual(plan.K, base.K)
                if plan.order == base.order:
                    continue
                changes[idx] += 1
                first = next(i for i in base.order if jobs[i][0] > jobs[i][1])
                j = base.order.index(first)
                chosen = plan.order[j]
                n, r, w, u = jobs[first]
                size, hot, due, use = jobs[chosen]
                self.assertGreater(size, n)
                self.assertLessEqual(size - hot, n - r)
                self.assertLessEqual(due, w)
                if idx == 1:
                    self.assertEqual((chosen, use), (base.order[j + 1], u))
                    self.assertEqual((base.keep[first], base.keep[chosen]), (r, hot))
                else:
                    self.assertEqual((w, due, n - r), (0, 0, size - hot))
        self.assertGreater(min(changes), 0)


if __name__ == "__main__":
    unittest.main()
