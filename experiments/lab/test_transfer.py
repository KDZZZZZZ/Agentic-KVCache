"""Checks for protocol separation and cache reuse in the transferred P1 grids."""

import tempfile
import unittest
from pathlib import Path

import engine as e
import matrix
import transfer as t


class TransferTest(unittest.TestCase):
    def test_grid(self):
        cases = list(t.grid("fixture", 500, 21180))
        self.assertEqual(len(cases), 45)
        a = [c for c in cases if c["protocol"] == "P1a"]
        self.assertEqual({c["capacity"] for c in a}, {11649, 19062, 26475})
        self.assertEqual({c["delta"] for c in a}, {100, 500, 1000})
        b = [c for c in t.grid("fixture", 1032, 1030) if c["protocol"] == "P1b"]
        self.assertEqual({c["capacity"] for c in b}, {629, 1030, 1431})
        self.assertEqual({c["delta"] for c in b}, {516, 1032, 2064})
        self.assertEqual({c["n"] for c in b}, {8, 12, 16, 20})

    def test_immediate_uses_estimate_and_releases(self):
        case = dict(protocol="P1b", capacity=2, n=2, delta=3)
        seq = [[e.simulator.Turn(2, 0, 10, 100)] * 6, [e.simulator.Turn(2, 0, 10, 500)] * 6]
        original = e.simulator.decide
        for name in ("A", "B", "D", "E", "Ours", "MDD-Guard"):
            result = t.replay(seq, case, 1, name, 16, "paired")
            self.assertEqual(result["recoveries"], 2)
            self.assertLess(result["makespan_us"], 100)
            self.assertIs(original, e.simulator.decide)
        self.assertEqual(t.replay(seq, case, 0, "Ours", 16, "paired")["recoveries"], 12)
        seq[0][0] = e.simulator.Turn(3, 0, 10, 100)
        self.assertEqual([turn for turn, ok in t.stages(case, seq) if not ok], [0, 1])

    def test_cache_splits_methods_and_preserves_original_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = dict(n_pages=2, gap_us=1, u_hat_us=3, use_us=4)
            path = root / "fixture.json"
            groups = {
                p: [dict(session_id=f"{p}_{i}", records=[record] * 6) for i in range(20)]
                for p in ("cal", *t.GROUPS)
            }
            matrix.dump(path, dict(dataset="fixture", baseline_page_us=1, sets=groups))
            tasks, skips = t.prepare([path], {"Ours": None})
            self.assertFalse(skips)
            self.assertEqual(sum(len(s["turns"]) for s, _, _ in tasks.values()), 783 + 108)
            new, _ = t.prepare([path], {"Ours": None, "MDD-Guard": None})
            self.assertEqual(len(set(new) - set(tasks)), 135)
            key = next(k for k, (s, _, _) in tasks.items() if len(s["turns"]) == 7)
            subset = {key: tasks[key]}
            initial = t.evaluate(subset, 1, root / "cache", False)
            self.assertEqual(initial, t.evaluate(subset, 1, root / "cache", True))
            self.assertEqual([r["turn"] for r in initial[key]], list(range(7)))


if __name__ == "__main__":
    unittest.main()
