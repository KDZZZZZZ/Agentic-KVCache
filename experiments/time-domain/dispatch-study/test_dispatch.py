from itertools import permutations, product
from random import Random
from types import SimpleNamespace
import unittest

import compare_dispatch as compare
import physical
from dispatch_rules import Dispatch, prefer_prefetch


class DispatchTests(unittest.TestCase):
    def test_pair_order_and_tie(self):
        wins = ties = losses = 0
        for a, b, w in product(range(1, 21), range(1, 21), range(1, 45)):
            ready = a + max(0, a + b - w)
            pre = max(0, b - w) + b + a
            self.assertEqual(ready - pre, max(a - max(w, b), -b))
            self.assertEqual(prefer_prefetch(a, b, w, 1), pre < ready)
            wins += pre < ready
            ties += pre == ready
            losses += pre > ready
        self.assertEqual((wins, ties, losses), (2470, 400, 14730))

    def test_actual_head_only_and_denials(self):
        rng = Random(7131)
        for _ in range(300):
            batch = rng.randint(1, 10)
            now = 7
            keys = list(range(rng.randrange(12)))
            rng.shuffle(keys)
            rows = {}
            for k in keys:
                size = rng.randint(1, 20)
                rows[k] = SimpleNamespace(
                    pages=size, host=rng.randrange(size), due=rng.randrange(40)
                )
            for mode in ("base", "plan", "mdd"):
                dispatch = Dispatch(mode)
                before = keys.copy()
                seq = dispatch.offers(
                    keys,
                    lambda k: rows[k].due <= now,
                    lambda k: rows[k].due - now,
                    lambda k: rows[k].pages - rows[k].host,
                    batch,
                )
                self.assertEqual(
                    list(seq), physical.independent(keys, rows, now, batch, mode)
                )
                self.assertEqual(keys, before)
                self.assertEqual(dispatch.counts["attempts"], len(keys))
        queue = [0, 1, 2]
        due = [0, 30, 1]
        # Even though 2 would be the cheapest prefetch, 1 is the prefetch head.
        self.assertEqual(
            next(
                Dispatch("mdd").offers(
                    queue,
                    lambda i: due[i] == 0,
                    due.__getitem__,
                    [5, 1, 1].__getitem__,
                    1,
                )
            ),
            0,
        )

    def test_pair_is_not_three_job_optimum(self):
        jobs = [(5, 0), (3, 6), (3, 6)]

        def cost(order):
            elapsed = total = 0
            for i in order:
                p, w = jobs[i]
                elapsed += p
                total += max(0, elapsed - w)
            return total

        self.assertFalse(prefer_prefetch(5, 3, 6, 1))
        self.assertEqual(min(cost(p) for p in permutations(range(3)) if p[0] == 0), 12)
        self.assertEqual(min(cost(p) for p in permutations(range(3))), 11)

    def test_forced_first_pair_bound(self):
        from verify_archive import pair_bound

        rng = Random(24081)
        for _ in range(200):
            jobs = [(rng.randint(1, 7), rng.randint(0, 15)) for _ in range(4)]
            p, w = zip(*jobs)
            d = [max(t, s) for t, s in jobs]
            bound = pair_bound(p, w, 0)
            forced = []
            for h in range(4):
                value = bound + sum(
                    max(0, p[h] + p[j] - d[j]) - max(0, p[h] + p[j] - max(d[h], d[j]))
                    for j in range(4)
                    if j != h
                )
                self.assertGreaterEqual(value, bound)
                if d[h] == min(d):
                    self.assertEqual(value, bound)
                forced.append(value)
            for order in permutations(range(4)):
                elapsed = total = 0
                for i in order:
                    elapsed += p[i]
                    total += max(0, elapsed - w[i])
                self.assertLessEqual(forced[order[0]], total)

    def test_small_capacity_examples(self):
        page = compare.lab.e.page
        jobs = [(2, 0, 0, 1), (1, 0, 1, 0)]
        self.assertEqual(
            [page.replay(jobs, 2, p, (0, 0), 1)[0] for p in [(0, 1), (1, 0)]], [5, 3]
        )
        jobs = [(2, 0, 0, 0), (1, 0, 1, 100)]
        self.assertEqual(
            [page.replay(jobs, 2, p, (0, 0), 1)[0] for p in [(0, 1), (1, 0)]], [4, 102]
        )

    def test_host_default_matches_base(self):
        with unittest.mock.patch.object(
            compare.panel, "planner", return_value=compare.panel.rank_first.decide
        ):
            row = compare.host_trial("base", 48, 0)
            actual = compare.host.replay(compare.panel.rank_first.decide, 48, 0)
            for k, v in actual.items():
                if k != "plan_cpu_ms":
                    self.assertEqual(row[k], v)
            self.assertGreaterEqual(row["attempts"], row["issues"])


if __name__ == "__main__":
    unittest.main()
