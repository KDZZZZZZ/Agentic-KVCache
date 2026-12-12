"""Offline checks of the P3b adapter against the paired P1 rule."""

import random
import unittest

from p3b_scale.triple import TripleAdapter
from simulator import Turn, simulate


class TripleTests(unittest.TestCase):
    def test_first_read_matches_p1(self):
        rng = random.Random(7159)
        reads = 0
        for _ in range(100):
            cap = rng.randrange(4, 16)
            free = cap
            jobs = []
            for _ in range(rng.randrange(2, 9)):
                n = rng.randint(1, cap)
                r = rng.randint(0, min(free, n))
                free -= r
                jobs.append((n, r, rng.randint(1, 20), 10))
            sids = list(map(str, range(len(jobs))))
            delta, batch = rng.randint(1, 6), rng.randint(2, 8)
            sim = simulate([[Turn(n, w, u, u)] for n, _, w, u in jobs], cap, delta,
                           "TripleKV-Oracle", batch=batch, mode="soft", profile="paired",
                           initial=[j[1] for j in jobs], actions=True)
            start = [e for e in sim["events"] if e["at"] == 0]
            target = next(((e["i"], e["pages"]) for e in start if e["event"] == "read_start"), None)
            drops = {e["i"]: e["pages"] for e in start if e["event"] == "evict"}
            actual = TripleAdapter(delta, batch).decide(sids, jobs, free, 0)
            self.assertEqual((actual["target"], actual["dropped"]), (target, drops), jobs)
            reads += target is not None
        self.assertTrue(0 < reads < 100)

    def test_ttl_and_arrival_during_read(self):
        a = TripleAdapter(10, 4)
        req = [(2, 0, 30, 1)]
        self.assertEqual(a.decide(["a"], req, 2, 1)["target"], (0, 2))
        a.started("a", 2)
        a.done("a", 3)
        self.assertEqual(a.rule.triple.classes[0], (2, 3, 1 + a.rule.triple.ttl))
        hot = [(2, 2, 1, 1)]
        self.assertEqual(a.decide(["a"], hot, 0, 4)["priority"], [2])
        self.assertEqual(a.decide(["a"], hot, 0, 1 + a.rule.triple.ttl)["priority"], [0])

        a = TripleAdapter(10, 4)
        a.decide(["b"], req, 2, 0)
        a.started("b", 2)
        a.arrive("b", 3)
        a.done("b", 4)
        a.started("b", 5)
        self.assertNotIn(0, a.rule.admitted)
        self.assertEqual(a.rule.triple.rank(0, 6, -1)[0], 0)
        self.assertIsNone(a.decide(["b"], req, 2, 6)["target"])

    def test_l1_watch_and_protected_victim(self):
        a = TripleAdapter(10, 4)
        a.observe("a", [(0, 64)], [], 10, 0, 64, pages=1)
        self.assertIn(("a", 0), a.rule.triple.watch)
        a.observe("a", [], [], 10, 2, 64, pages=1)
        self.assertIn(0, a.rule.admitted)
        self.assertNotIn(("a", 0), a.rule.triple.watch)
        a.arrive("a", 3)
        a.observe("a", [(0, 64)], [], 10, 4, 64, pages=1)
        self.assertNotIn("a", a.gpu)

        a = TripleAdapter(10, 4)
        jobs = [(1, 1, 1, 5), (1, 0, 5, 5)]
        out = a.decide(["warm", "cold"], jobs, 0, 0)
        self.assertEqual((out["priority"], out["target"], out["denied"]), ([1, 0], None, [1]))
        # A changed job index must not move the protection to a different session.
        again = a.decide(["cold", "warm"], jobs[::-1], 1, 1)
        self.assertEqual((again["priority"], again["target"]), ([0, 1], (0, 1)))


if __name__ == "__main__":
    unittest.main()
