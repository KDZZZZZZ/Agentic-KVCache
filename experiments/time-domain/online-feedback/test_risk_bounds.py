"""Check the risk and canonical threshold against individual physical slots."""

from fractions import Fraction
from heapq import heappop, heappush
from math import inf
from random import Random
import unittest

from risk_bounds import floor, risk


def simulate(jobs, capacity, delta, order, keep, immediate):
    """Independent tiny-instance replay, one heap entry per available slot."""
    available = [0] * (capacity - sum(keep))
    starts = [0] * len(jobs)
    lane = last = 0
    if immediate:
        for i, (n, _, w, u) in enumerate(jobs):
            if n == keep[i]:
                starts[i] = w
                for _ in range(n):
                    heappush(available, w + u)
    for i in order:
        n, _, w, u = jobs[i]
        if immediate and n == keep[i]:
            continue
        for _ in range(n - keep[i]):
            if not available:
                return None
            lane = max(lane, heappop(available)) + delta
        starts[i] = max(w, lane, 0 if immediate else last)
        last = starts[i]
        for _ in range(n):
            heappush(available, starts[i] + u)
    return starts


def canonical(jobs, order, total):
    keep = [0] * len(jobs)
    for i in order:
        keep[i] = min(total, jobs[i][1])
        total -= keep[i]
    return tuple(keep)


def sample(rng):
    m = rng.randint(1, 7)
    left = m
    jobs = []
    for _ in range(rng.randint(1, 5)):
        n = rng.randint(1, m)
        r = rng.randint(0, min(left, n))
        left -= r
        jobs.append(
            (n, r, Fraction(rng.randrange(12), 3), Fraction(rng.randrange(12), 5))
        )
    order = list(range(len(jobs)))
    rng.shuffle(order)
    return jobs, m, Fraction(rng.randint(1, 6), rng.randint(1, 4)), order


class RiskTests(unittest.TestCase):
    def test_fractional_delay_and_exact_boundary(self):
        jobs = [(2, 2, Fraction(1, 4), 1)]
        for immediate in (True, False):
            args = jobs, 2, Fraction(2, 3), (0,), (2,)
            self.assertEqual(risk(*args, (0,), immediate=immediate), Fraction(13, 12))
            self.assertEqual(
                floor(*args, immediate=immediate, tolerance=Fraction(5, 12)), 1
            )
            self.assertEqual(
                floor(*args, immediate=immediate, tolerance=Fraction(2, 5)), 2
            )
            self.assertEqual(
                floor(*args, immediate=immediate, tolerance=Fraction(13, 12)), 0
            )

    def test_recycled_slot_for_previously_hot_job(self):
        jobs = [(1, 0, 0, 0), (2, 2, 0, 0)]
        args = jobs, 2, 1, (0, 1), (0, 2)
        self.assertEqual(risk(*args, (0, 0), immediate=True), inf)
        self.assertEqual(floor(*args, immediate=True, tolerance=10**9), 2)
        for duration in (1, 10, 10**12):
            scenario = [(1, 0, 0, duration), jobs[1]]
            for keep, expected in (((0, 2), 0), ((0, 0), duration + 2)):
                self.assertEqual(
                    simulate(scenario, 2, 1, (0, 1), keep, True)[1], expected
                )

    def test_unsupported_rank_after_unbounded_prefix(self):
        jobs = [(3, 0, 0, 0), (1, 1, 0, 1), (1, 1, 0, 1), (1, 1, 0, 1)]
        with self.assertRaisesRegex(ValueError, "recycled"):
            risk(jobs, 3, 1, range(4), (0, 1, 1, 0), (0, 0, 0, 1), immediate=True)

    def test_domain_and_empty(self):
        jobs = [(2, 1, 0, 1), (1, 1, 0, 1)]
        for immediate in (False, True):
            self.assertEqual(risk([], 1, 1, (), (), (), immediate=immediate), 0)
            self.assertEqual(floor([], 1, 1, (), (), immediate=immediate), 0)
            with self.assertRaisesRegex(ValueError, "recycled"):
                risk(jobs, 2, 1, (0, 1), (0, 0), (0, 1), immediate=immediate)
            with self.assertRaises(ValueError):
                floor(jobs, 2, 1, (0, 1), (1, 0), immediate=immediate, tolerance=-1)
            with self.assertRaises(ValueError):
                risk(jobs, 2, 1, (0, 1), (1, 0), (2, 0), immediate=immediate)
            with self.assertRaisesRegex(ValueError, "canonical"):
                floor(jobs, 3, 1, (0, 1), (0, 1), immediate=immediate)
        with self.assertRaisesRegex(ValueError, "infeasible"):
            risk(jobs, 2, 1, (0, 1), (0, 1), (0, 0))

    def test_random_vectors_and_later_scenarios(self):
        rng = Random(49321)
        finite = unbounded = rejected = positive = 0
        for _ in range(1200):
            jobs, m, d, order = sample(rng)
            old, new = (tuple(rng.randint(0, j[1]) for j in jobs) for _ in range(2))
            for immediate in (False, True):
                base = simulate(jobs, m, d, order, old, immediate)
                if base is None:
                    continue
                # Recycled slots = prefix demand plus trailing protection beyond M.
                p = 0
                allowed = True
                for h, i in enumerate(order):
                    p += jobs[i][0]
                    tail = order[h + 1 :]
                    if p + sum(new[j] for j in tail) > max(
                        m, p + sum(old[j] for j in tail)
                    ):
                        allowed = False
                if not allowed:
                    with self.assertRaises(ValueError):
                        risk(jobs, m, d, order, old, new, immediate=immediate)
                    rejected += 1
                    continue
                bound = risk(jobs, m, d, order, old, new, immediate=immediate)
                if bound == inf:
                    unbounded += 1
                    continue
                finite += 1
                positive += bound > 0
                for t in range(4):
                    scenario = [
                        (n, r, w + t * rng.randrange(30), u + t * rng.randrange(20))
                        for n, r, w, u in jobs
                    ]
                    a = simulate(scenario, m, d, order, old, immediate)
                    b = simulate(scenario, m, d, order, new, immediate)
                    self.assertIsNotNone(a)
                    self.assertIsNotNone(b)
                    delay = max(0, max(y - x for x, y in zip(a, b)))
                    self.assertLessEqual(delay, bound)
                    if not t:
                        self.assertEqual(delay, bound)
        self.assertGreater(min(finite, unbounded, rejected, positive), 0)

    def test_scan_all_canonical_cuts(self):
        rng = Random(4922)
        for _ in range(450):
            jobs, m, d, order = sample(rng)
            total = rng.randint(0, sum(j[1] for j in jobs))
            old = canonical(jobs, order, total)
            for immediate in (False, True):
                if simulate(jobs, m, d, order, old, immediate) is None:
                    continue
                bounds = [
                    risk(
                        jobs,
                        m,
                        d,
                        order,
                        old,
                        canonical(jobs, order, k),
                        immediate=immediate,
                    )
                    for k in range(total + 1)
                ]
                for tol in (0, Fraction(2, 3), 5, 10000):
                    limit = floor(
                        jobs, m, d, order, old, immediate=immediate, tolerance=tol
                    )
                    self.assertEqual(
                        [k for k, b in enumerate(bounds) if b <= tol],
                        list(range(limit, total + 1)),
                    )


if __name__ == "__main__":
    unittest.main()
