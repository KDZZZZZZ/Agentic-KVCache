"""Check suffix exchanges using individual slots and paired soft execution."""

import unittest
from fractions import Fraction
from itertools import product
from random import Random
from unittest.mock import patch

from release_vector import Decision, decide, page, redistribute, solve
from test_risk_bounds import simulate
from validate_batch import e


def exhaustive(jobs, capacity, delta, base):
    """Choose lexicographically most protected jobs among equal-clock vectors."""
    order = base.order
    h = next((p for p, i in enumerate(order) if jobs[i][0] > jobs[i][1]), None)
    if h is None or capacity <= max(j[0] for j in jobs):
        return None
    movable = [i for i in order[h + 1 :] if jobs[i][0] != jobs[i][1] or jobs[i][2]]
    n, r, _, _ = jobs[order[h]]
    need = min(n - r, 16) + sum(j[1] for j in jobs) - capacity
    if not 0 < need <= sum(jobs[i][1] - base.keep[i] for i in movable):
        return None
    movable.sort(key=lambda i: (bool(jobs[i][2]), base.starts[i] + jobs[i][3]))
    choices = [
        range(r + 1) if i in movable else (base.keep[i],)
        for i, (_, r, _, _) in enumerate(jobs)
    ]
    total = sum(base.keep)
    candidates = (
        keep
        for keep in product(*choices)
        if sum(keep) == total
        and simulate(jobs, capacity, delta, order, keep, False) == list(base.starts)
    )
    return max(candidates, key=lambda keep: tuple(keep[i] for i in movable))


class ReleaseVectorTests(unittest.TestCase):
    def test_small_vectors(self):
        rng = Random(873)
        eligible = changed = 0
        for trial in range(1200):
            delta: int | Fraction = 1 if trial % 2 else Fraction(2, 3)
            jobs = []
            for _ in range(rng.randint(3, 5)):
                n = rng.randint(1, 7)
                r = rng.randint(0, min(n, 3))
                w = rng.choice((0, rng.randint(1, 20))) * delta
                jobs.append((n, r, w, rng.randrange(9) * delta))
            capacity = max(
                max(j[0] for j in jobs), sum(j[1] for j in jobs) + rng.randrange(3)
            )
            order = list(range(len(jobs)))
            rng.shuffle(order)
            base = page.fixed(jobs, capacity, tuple(order), delta)
            oracle = exhaustive(jobs, capacity, delta, base)
            actual = redistribute(jobs, capacity, delta, base)
            self.assertEqual(actual, base.keep if oracle is None else oracle)
            eligible += oracle is not None
            changed += actual != base.keep
        self.assertGreater(eligible, 50)
        self.assertGreater(changed, 5)

    def test_no_missing_pages(self):
        self.assertEqual(decide([], 1, 1).keep, ())
        self.assertEqual(decide([(2, 2, 0, 1)], 3, 1).keep, (2,))

    def test_first_batch_gate(self):
        jobs = [(20, 2, 0, 1), (24, 16, 55, 3), (24, 16, 0, 8)]
        # Although 18 pages are missing, the first read can take only 16.
        for capacity, expected in ((49, (2, 13, 16)), (50, (2, 16, 14))):
            base = page.fixed(jobs, capacity, (0, 1, 2), 1)
            self.assertEqual(redistribute(jobs, capacity, 1, base), expected)

    def test_same_clocks_different_evictions(self):
        jobs = [(6, 2, 0, 1), (4, 3, 9, 3), (7, 3, 0, 8)]
        base = solve(jobs, 9, 1)
        plan = decide(jobs, 9, 1)
        self.assertEqual((base.L, base.U, base.K), (3, 5, 5))
        self.assertEqual(base.order, (0, 1, 2))
        self.assertEqual((plan.order, plan.delay), (base.order, (0, 0, 0)))
        self.assertEqual((base.keep, plan.keep), ((2, 3, 0), (2, 0, 3)))
        traces = [[e.simulator.Turn(n, w, u, u)] for n, _, w, u in jobs]

        def original(current, capacity, delta):
            p = solve(current, capacity, delta)
            return Decision(p.order, p.keep, (0,) * len(current))

        for policy, keep, victim, wait in (
            (original, base.keep, 2, 23),
            (decide, plan.keep, 1, 20),
        ):
            for immediate in (False, True):
                starts = simulate(jobs, 9, 1, base.order, keep, immediate)
                self.assertEqual(starts, [4, 9, 14])
                self.assertEqual(sum(starts) - sum(j[2] for j in jobs), 18)
            with patch.object(e.simulator, "decide", lambda _, *args: policy(*args)):
                out = e.simulator.simulate(
                    traces,
                    9,
                    1,
                    "Ours",
                    initial=[2, 3, 3],
                    batch=16,
                    profile="paired",
                    mode="soft",
                    refresh_on_return=True,
                    respect_order=True,
                    actions=True,
                )
            self.assertEqual(out["J_us"], wait)
            for event, expected in (("evict", (victim, 3)), ("read_start", (0, 4))):
                action = next(t for t in out["events"] if t["event"] == event)
                self.assertEqual((action["i"], action["pages"]), expected)


if __name__ == "__main__":
    unittest.main()
