"""Small independent checks for interval and grouping semantics."""

import random
import unittest
from collections import Counter

import numpy as np
from extract import intervals, merge
from local_sources import group_totals
from sweep import subtract, sweep


class WorkloadTests(unittest.TestCase):
    def test_batch_filter_and_clock(self):
        counts = Counter()
        stamp = "2026-06-01T00:00:00.100000000Z"
        record = dict(timestamp=stamp, duration_ms=12.5, function_calls=[{}, {}])
        actual = intervals(
            [record, dict(record, function_calls=[]), dict(record, duration_ms=None)], "tools", counts
        )
        self.assertEqual(actual, [(100000, 112500)])
        self.assertEqual(counts["empty_batches"], 1)
        self.assertEqual(counts["tools"], 2)
        self.assertEqual(counts["tools_invalid"], 1)

    def test_session_is_counted_once(self):
        tools = merge([(10, 20), (15, 30), (30, 32), (32, 32), (40, 50)])
        self.assertEqual(tools, [(10, 32), (40, 50)])
        self.assertEqual(
            list(subtract(tools, [(0, 12), (14, 18), (19, 43)])), [(12, 14), (18, 19), (43, 50)]
        )

    def test_no_spurious_peak_at_boundary(self):
        info, hist, avg, peak = sweep(np.array([[-2, 5], [5, 8], [8, 8], [15, 24]]), 20, 5)
        self.assertEqual(info["peak"], 1)
        self.assertEqual(hist.tolist(), [7, 13])
        self.assertEqual(peak.tolist(), [1, 1, 0, 1])
        self.assertEqual(avg.tolist(), [1, 0.6, 0, 1])

    def test_direct_clock_agrees_with_sweep(self):
        rng = random.Random(72)
        recorded = []
        expected = np.zeros(100, dtype=int)
        for _ in range(10):

            def generate():
                return [sorted((rng.randint(-5, 107), rng.randint(-5, 107))) for _ in range(4)]

            tools = generate()
            calls = generate()
            recorded.extend(subtract(merge(tools), merge(calls)))
            for t in range(100):
                expected[t] += any(a <= t < b for a, b in tools) and not any(
                    a <= t < b for a, b in calls
                )
        info, hist, mean, peak = sweep(np.asarray(recorded), 100, 10)
        np.testing.assert_array_equal(hist, np.bincount(expected))
        np.testing.assert_array_equal(peak, expected.reshape(10, 10).max(axis=1))
        np.testing.assert_allclose(mean, expected.reshape(10, 10).mean(axis=1))
        self.assertEqual(info["p95"], int(sorted(expected)[94]))

    def test_local_grouping(self):
        chains = [[1, 3], [7, 5], [2, 4]]
        self.assertEqual(list(group_totals(chains, 2)), [8, 9, 3, 8, 9, 7])
        self.assertEqual(list(group_totals(chains, 3)), [10, 12])
        with self.assertRaises(ValueError):
            list(group_totals(chains, 4))


if __name__ == "__main__":
    unittest.main()
