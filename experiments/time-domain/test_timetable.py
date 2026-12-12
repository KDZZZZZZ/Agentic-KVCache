"""Independent small-instance check of all feasible retention totals and waiting area."""

import json
import random
import sys
import unittest
from collections import Counter
from fractions import Fraction
from itertools import combinations_with_replacement, product
from math import lcm
from pathlib import Path

from timetable import feasible_retention, waiting_area


def page_search(jobs, capacity, starts, delta):
    """Enumerate every initial trim, page read and idle tick on an exact grid.

    Starts are fixed, so a loaded page occupies a slot until its owner's
    specified release. A read initiated at t must fit immediately, even if
    another use finishes before the read ends. No scheduling theorem is used.
    """
    if any(t < j[2] for j, t in zip(jobs, starts)):
        return set()
    scale = lcm(delta.denominator, *(v.denominator for v in starts), *(j[3].denominator for j in jobs))
    duration = int(delta * scale)
    deadlines = [int(t * scale) for t in starts]
    releases = [int((t + j[3]) * scale) for j, t in zip(jobs, starts)]
    sizes = tuple(j[0] for j in jobs)
    cache: dict[tuple[int, tuple[int, ...]], bool] = {}

    def search(t, loaded):
        if loaded == sizes:
            return True
        if (t, loaded) in cache:
            return cache[t, loaded]
        missing = [i for i, n in enumerate(sizes) if loaded[i] < n]
        if any(t + duration > deadlines[i] for i in missing):
            return False
        occupied = sum(k for k, end in zip(loaded, releases) if t < end)
        if occupied < capacity:
            for i in missing:
                after = loaded[:i] + (loaded[i] + 1,) + loaded[i + 1 :]
                if search(t + duration, after):
                    cache[t, loaded] = True
                    return True
        cache[t, loaded] = search(t + 1, loaded)
        return cache[t, loaded]

    return {sum(hot) for hot in product(*(range(j[1] + 1) for j in jobs)) if search(0, hot)}


def grid():
    # Exhaustive up to relabeling. Each row is (pages, hot, return, hold, start).
    for capacity in (1, 2, 3):
        rows = [
            (n, r, 0, u, a)
            for n in range(1, min(2, capacity) + 1)
            for r in range(n + 1)
            for u in (0, 2)
            for a in (0, 1, 3, 5)
        ]
        for group in combinations_with_replacement(rows, 3):
            if sum(j[1] for j in group) > capacity:
                continue
            for delta in (1, 2):
                yield [j[:4] for j in group], capacity, [j[4] for j in group], delta


SEED = 831267


def rational_cases():
    rng = random.Random(SEED)
    for _ in range(1000):
        capacity = rng.randint(1, 4)
        free = capacity
        jobs, starts = [], []
        for _ in range(rng.randint(1, 4)):
            size = rng.randint(1, capacity)
            hot = rng.randint(0, min(size, free))
            free -= hot
            start = rng.randint(0, 14)
            due = rng.randint(0, start + 1)
            jobs.append((size, hot, Fraction(due, 2), Fraction(rng.randint(0, 5), 2)))
            starts.append(Fraction(start, 2))
        yield jobs, capacity, starts, Fraction(rng.randint(1, 4), 2)


class TimetableTests(unittest.TestCase):
    report: dict[str, dict[str, int]] = {}

    def test_against_page_search(self):
        for name, cases in (("three_job_grid", grid()), ("half_tick_random", rational_cases())):
            counts: Counter[str] = Counter()
            for jobs, capacity, starts, delta in cases:
                valid = page_search(jobs, capacity, starts, delta)
                predicted = feasible_retention(jobs, capacity, starts, delta)
                self.assertEqual(valid, set(predicted), (jobs, capacity, starts, delta))
                counts["timetables"] += 1
                counts["retention_totals_checked"] += 1 + sum(j[1] for j in jobs)
                counts["feasible"] += bool(valid)
                counts["multiple_valid_totals"] += len(valid) > 1
                counts["ties"] += len(starts) != len(set(starts))
                counts["zero_hold"] += any(j[3] == 0 for j in jobs)
                if all(t >= j[2] for t, j in zip(starts, jobs)):
                    self.assertEqual(
                        waiting_area(jobs, starts), sum(t - j[2] for j, t in zip(jobs, starts))
                    )
                    counts["area_checks"] += 1
            self.report[name] = dict(counts, mismatches=0)

    def test_boundaries(self):
        self.assertEqual(feasible_retention([], 1, []), range(1))
        self.assertEqual(waiting_area([], []), 0)
        self.assertFalse(feasible_retention([(1, 1, 2, 0)], 1, [1]))
        # Both base inequalities hold. At t=4, B must have a slot already
        # reserved (U=0). At t=5, the third read cannot yet finish (L=1).
        jobs = [(1, 0, 0, 1), (1, 0, 0, 2), (1, 1, 0, 0)]
        self.assertFalse(feasible_retention(jobs, 2, [2, 4, 5], 2))
        self.assertFalse(page_search(jobs, 2, [2, 4, 5], 2))
        self.assertEqual(feasible_retention(jobs, 2, [2, 4, 6], 2), range(1))
        huge = 2**52
        self.assertEqual(feasible_retention([(huge, huge, 0, 1)], huge, [huge]), range(huge + 1))
        with self.assertRaises(ValueError):
            feasible_retention(jobs, 2, [2, 4], 2)
        with self.assertRaises(ValueError):
            waiting_area([(1, 0, 3, 0)], [1])


if __name__ == "__main__":
    write = "--report" in sys.argv
    if write:
        sys.argv.remove("--report")
    suite = unittest.main(exit=False)
    if not suite.result.wasSuccessful():
        raise SystemExit(1)
    if write:
        target = Path(__file__).resolve().parent / "results" / "timetables.json"
        target.parent.mkdir(exist_ok=True)
        result = dict(seed=SEED, **TimetableTests.report)
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(result)
