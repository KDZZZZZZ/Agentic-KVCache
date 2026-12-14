"""Compare the protected first action with independent exhaustive allocations."""

from itertools import accumulate, combinations_with_replacement, product
from random import Random
import unittest

import rank_first as rank


def certificate(jobs, capacity, decision, reserve):
    """Independent necessary rank bounds on the returned, missing set."""
    due = [i for i, (n, r, w, _) in enumerate(jobs) if not w and r < n]
    charged = sum(n for n, r, w, _ in jobs if n == r and not w)
    x = min(jobs[i][0] - jobs[i][1] for i in due)
    head = next(i for i in decision.order if jobs[i][0] > jobs[i][1])
    budget = capacity - charged - x - reserve
    z = sorted(jobs[i][0] - decision.keep[i] - x * (i == head) for i in due)
    work = accumulate(sorted(jobs[i][0] - jobs[i][1] for i in due))
    total = accumulate(sorted(jobs[i][0] for i in due))
    lower = [max(a, b - budget) - x for a, b in zip(work, total)]
    return z, lower


def oracle(jobs, capacity, extra):
    """Try every due leader and every integer protection. Do not assume a cut."""
    due = [i for i, (n, r, w, _) in enumerate(jobs) if not w and r < n]
    fixed = sum(n for n, r, w, _ in jobs if n == r and not w)
    x = min(jobs[i][0] - jobs[i][1] for i in due)
    for j in due:
        size, hot, _, _ = jobs[j]
        others = [i for i in due if i != j]
        left = capacity - fixed - size - extra
        for k in product(*(range(jobs[i][1] + 1) for i in others)):
            if sum(k) <= left:
                yield sorted(
                    [size - hot - x] + [jobs[i][0] - p for i, p in zip(others, k)]
                )


def grid():
    """All unordered positive-miss instances on up to four jobs and four pages/job."""
    types = [(n, r, 0, 1) for n in range(1, 5) for r in range(n)]
    cases = trials = tight = 0
    for count in range(1, 5):
        for jobs in combinations_with_replacement(types, count):
            cold = max(n - r for n, r, _, _ in jobs)
            hot = sum(r for _, r, _, _ in jobs)
            lo = max(hot, max(n for n, *_ in jobs))
            for batch in range(cold, 5):
                for cap in range(lo, hot + cold + batch + 1):
                    for reserve in (False, True):
                        a = rank.atomic(jobs, cap, 1, batch=batch, reserve=reserve)
                        if a is None:
                            continue
                        cases += 1
                        b = batch if reserve else 0
                        z, lower = certificate(jobs, cap, a, b)
                        x = min(n - r for n, r, _, _ in jobs)
                        if (
                            z[0] != 0
                            or sum(a.keep) != min(hot, cap - x - b)
                            or a.keep[a.order[0]] != jobs[a.order[0]][1]
                        ):
                            raise AssertionError((jobs, cap, b, a))
                        certified = list(accumulate(z)) == lower
                        tight += certified
                        for other in oracle(jobs, cap, b):
                            trials += 1
                            if z > other or any(
                                bound > value
                                for bound, value in zip(lower, accumulate(other))
                            ):
                                raise AssertionError((jobs, cap, b, a, z, lower, other))
    return cases, trials, tight


class FirstActionTests(unittest.TestCase):
    def test_exhaustive_grid(self):
        self.assertEqual(grid(), (20194, 601968, 19422))

    def test_mixed_returns_and_common_insertions(self):
        rng = Random(67413)
        for _ in range(500):
            jobs = [(1, 0, 0, 3)]
            for _ in range(rng.randrange(6)):
                n = rng.randint(1, 6)
                jobs.append(
                    (n, rng.randint(0, n), rng.choice([0, 0, 1, 20]), rng.randint(0, 8))
                )
            rng.shuffle(jobs)
            cap = max(
                sum(j[1] for j in jobs),
                sum(n for n, r, w, _ in jobs if not w and n == r) + 7,
            )
            a = rank.decide(jobs, cap, 3, batch=6)
            self.assertEqual(sorted(a.order), list(range(len(jobs))))
            self.assertTrue(all(0 <= k <= j[1] for k, j in zip(a.keep, jobs)))
            self.assertTrue(
                all(
                    a.keep[i] == n
                    for i, (n, r, w, _) in enumerate(jobs)
                    if n == r and not w
                )
            )
            z, lower = certificate(jobs, cap, a, 6)
            extra = [rng.randint(0, 8) for _ in range(rng.randrange(5))]
            for other in oracle(jobs, cap, 6):
                self.assertLessEqual(sorted(z + extra), sorted(other + extra))
                if list(accumulate(z)) == lower:
                    self.assertTrue(
                        all(
                            left <= right
                            for left, right in zip(
                                accumulate(sorted(z + extra)),
                                accumulate(sorted(other + extra)),
                            )
                        )
                    )

    def test_minimax_pressure_with_unprotected_pages(self):
        # At every pressure y let the competitor choose its cut after seeing y.
        # Our adversary may instead take any unprotected pages, including those
        # of future sessions outside the objective.
        rng = Random(136790)
        for _ in range(250):
            batch = 4
            jobs = [(2, 1, 0, 3)]
            for _ in range(rng.randrange(1, 5)):
                n = rng.randint(1, 4)
                jobs.append((n, rng.randint(0, n - 1), 0, 5))
            jobs.append((4, 4, 15, 10))
            cap = max(6, sum(r for n, r, _, _ in jobs) + rng.randrange(4))
            a = rank.decide(jobs, cap, 1, batch=batch)
            head = a.order[0]
            budgeted, _ = certificate(jobs, cap, a, batch)
            worst, informed = [], []
            for pressure in range(batch + 1):
                # At this point only the first request has received a page.
                total = min(sum(r for n, r, _, _ in jobs), cap - pressure - 1)
                live = []
                ranges = [range(k, j[1] + 1) for k, j in zip(a.keep, jobs)]
                for hot in product(*ranges):
                    if sum(hot) == total:
                        live.append(
                            sorted(
                                n - hot[i] - (i == head)
                                for i, (n, _, w, _) in enumerate(jobs)
                                if not w
                            )
                        )
                worst.append(max(live))
                informed.append(min(oracle(jobs, cap, pressure)))
            self.assertEqual(max(worst), budgeted)
            self.assertEqual(max(informed), budgeted)
            self.assertEqual(worst[-1], budgeted)

    def test_repeated_common_insertions(self):
        rng = Random(35541)

        def finish(work, arrivals):
            # One page per tick, shortest remaining first. Preserve the
            # completions credited at the comparison boundary.
            result = [0] * work.count(0)
            queue = [x for x in work if x]
            for t in range(100):
                queue.extend(arrivals.get(t, []))
                if queue:
                    queue.sort(reverse=True)
                    queue[-1] -= 1
                    if queue[-1] == 0:
                        queue.pop()
                        result.append(t + 1)
            self.assertFalse(queue)
            return result

        for _ in range(200):
            jobs = [(1, 0, 0, 2), (3, 2, 0, 4)]
            for _ in range(3):
                n = rng.randint(1, 5)
                jobs.append((n, rng.randrange(n), 0, 2))
            cap = max(6, sum(j[1] for j in jobs))
            p = rank.decide(jobs, cap, 1, batch=5)
            z, lower = certificate(jobs, cap, p, 5)
            arrivals = {t: [rng.randint(1, 6) for _ in range(2)] for t in (0, 3, 8)}
            first = finish(z, arrivals)
            for other in oracle(jobs, cap, 5):
                second = finish(other, arrivals)
                self.assertLessEqual(first, second)
                if list(accumulate(z)) == lower:
                    self.assertTrue(all(a <= b for a, b in zip(first, second)))

    def test_partial_winner_precedes_smaller_cold_job(self):
        # After reading 0, only ten pages can be protected. Job 1 can reach
        # two misses. Cold job 2 needs three.
        jobs = [(1, 0, 0, 1), (12, 11, 0, 1), (3, 0, 0, 1)]
        a = rank.decide(jobs, 14, 1, batch=3)
        self.assertEqual((a.order, a.keep), ((0, 1, 2), (0, 10, 0)))

    def test_tie_and_noncomparability(self):
        jobs = [(9, 8, 0, 3), (1, 0, 0, 3), (6, 4, 0, 3), (6, 4, 0, 3)]
        a = rank.decide(jobs, 25, 1)
        z, lower = certificate(jobs, 25, a, 16)
        self.assertEqual(a.order[0], 1)
        self.assertEqual(z, [0, 1, 6, 6])
        other = [0, 2, 2, 9]
        self.assertIn(other, oracle(jobs, 25, 16))
        self.assertGreater(sum(accumulate(z)), sum(accumulate(other)))
        self.assertNotEqual(list(accumulate(z)), lower)

    def test_unknown_batch_and_no_due(self):
        jobs = [(4, 4, 2, 3), (3, 1, 3, 3), (5, 5, 10, 3)]
        a = rank.decide(jobs, 10, 1, batch=4)
        self.assertEqual((a.order, a.keep), ((0, 1, 2), (4, 0, 0)))
        hot = [(5, 5, 10, 1), (4, 4, 2, 1)]
        self.assertEqual(rank.decide(hot, 9, 1, batch=4).keep, (1, 4))
        self.assertEqual(rank.decide(hot, 9, 1, batch=4, reserve=False).keep, (5, 4))

    def test_frontier_earliest_and_reserve(self):
        from host_cal import select_main

        engine = select_main.e
        path = engine.LAB / "planners/Rank-Frontier.py"
        module = engine.plugin(path, engine.sha(path))
        # A one-page prefetch due in two ticks beats a six-page demand.
        jobs = [(6, 0, 0, 1), (5, 4, 2, 1), (2, 2, 1, 4)]
        self.assertEqual(rank.decide(jobs, 32, 1).order[0], 0)
        self.assertEqual(module.decide(jobs, 32, 1).order, (2, 1, 0))
        # The additional imminent hot prefix no longer fits beside the reserve.
        guarded = [(3, 0, 0, 5), (2, 1, 1, 4), (6, 6, 2, 3)]
        self.assertEqual(module.decide(guarded, 19, 2), rank.decide(guarded, 19, 2))

        rng = Random(97135)
        for _ in range(500):
            d = rng.randint(1, 6)
            jobs = [(3, 0, 0, 1)]
            for _ in range(rng.randint(1, 5)):
                n = rng.randint(1, 6)
                jobs.append(
                    (n, rng.randint(0, n), rng.randint(0, 20), rng.randint(0, 10))
                )
            rng.shuffle(jobs)
            end = min(max(w, (n - r) * d) for n, r, w, _ in jobs if n > r)
            # Charge the hot predecessors of the first predicted completion.
            ready = sum(n for n, r, w, _ in jobs if n == r and w <= end)
            cap = max(sum(j[1] for j in jobs), 16 + 6 + ready)
            p = module.decide(jobs, cap, d)
            i = next(i for i in p.order if jobs[i][0] > jobs[i][1])
            n, r, w, _ = jobs[i]
            self.assertEqual(max(w, (n - r) * d), end)
            self.assertEqual(p.keep[i], r)
            self.assertLessEqual(sum(p.keep) + n - r + 16, cap)
            cohort = [(n, r, int(w > end), u) for n, r, w, u in jobs]
            z, _ = certificate(cohort, cap, p, 16)
            self.assertEqual(z, min(oracle(cohort, cap, 16)))

    def test_streaming_and_small_pool_fallback(self):
        for jobs, cap in (
            ([(17, 0, 0, 7), (4, 3, 10, 6)], 64),
            ([(6, 2, 0, 7), (8, 8, 0, 6)], 29),
        ):
            self.assertIsNone(rank.atomic(jobs, cap, 3))
            p = rank.lazy_prefix.solve(jobs, cap, 3)
            for reserve in (False, True):
                a = rank.decide(jobs, cap, 3, reserve=reserve)
                self.assertEqual((a.order, a.keep, a.delay), (p.order, p.keep, (0, 0)))
        with self.assertRaises(ValueError):
            rank.decide([(1, 1, 0, 1)], 3, 1, batch=0)
        with self.assertRaises(ValueError):
            rank.decide([(1, 2, 0, 1)], 3, 1)


if __name__ == "__main__":
    unittest.main()
