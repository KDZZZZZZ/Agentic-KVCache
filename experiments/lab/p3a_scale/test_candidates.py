"""Exercise the P3a supplement without file measurements, Torch or a GPU."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p3a_scale import candidates as c  # noqa: E402


class Candidates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sources, cls.choose = c.planners()
        _, cls.traces, cls.sizes, cls.caps = c.high.snapshot()
        cls.cfg = json.loads((c.HERE / "results" / c.BASE / "manifest.json").read_text())

    def test_balanced_complete(self):
        schedule = list(c.schedule())
        self.assertEqual(len(set(schedule)), len(c.high.LEVELS) * c.REPEATS * len(c.METHODS))
        for n in c.high.LEVELS:
            orders = [[m for k, i, m in schedule if (k, i) == (n, rep)] for rep in range(3)]
            self.assertEqual(len({o[0] for o in orders}), 3)
            for order in orders:
                self.assertCountEqual(order, c.METHODS)
        rows = [dict(n=n, repeat=i, policy=m, J_us=10 if m == "A" else 5) for n, i, m in schedule]
        pairs = list(c.compare(rows))
        self.assertEqual(len(pairs), len(c.high.LEVELS) * len(c.high.POLICIES) * (len(c.METHODS) - 1))
        self.assertTrue(all(p["gain_pct"] == 50 for p in pairs if p["control"] == "A"))
        with self.assertRaises(ValueError):
            list(c.compare(rows[:-1]))
        with self.assertRaises(ValueError):
            list(c.compare(rows + rows[:1]))

    def test_cache_identity_and_corruption(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "case.json.gz"
            c.save(path, {"J_us": 16})
            self.assertEqual(c.load(path), {"J_us": 16})
            other = path.with_name("other.json.gz")
            other.write_bytes(path.read_bytes())
            with self.assertRaisesRegex(ValueError, "other.json.gz"):
                c.load(other)
            path.write_bytes(path.read_bytes()[:-5])
            with self.assertRaises((OSError, EOFError)):
                c.load(path)

    def test_planner_and_trace_parity(self):
        original = c.lab.simulator.decide
        n = min(c.high.LEVELS)
        for name in c.METHODS:
            with self.subTest(policy=name):
                with c.binding(name, self.choose[name]) as dispatch:
                    result = c.high.simulate(self.traces[:n], self.caps[n], self.cfg["calibration"], dispatch,
                                             batch=self.cfg["batch"], mode="soft", profile="paired",
                                             actions=True, trace_plans=True)
                self.assertIs(c.lab.simulator.decide, original)
                result.update(c.high.metrics(result, n, self.caps[n]))
                result.update(n=n, repeat=0, policy=name, dispatch=dispatch, capacity=self.caps[n],
                              delivery=[{"pages": e["pages"]} for e in result["events"] if e["event"] == "read_start"],
                              logical_read_bytes=result["read_pages"] * self.cfg["page_bytes"])
                row = json.loads(json.dumps(result))
                args = ((n, 0, name), self.traces, self.sizes, self.caps[n], self.cfg, self.choose[name])
                c.validate(row, *args)
                row["events"][0]["order"].reverse()
                with self.assertRaisesRegex(ValueError, "planner"):
                    c.validate(row, *args)


if __name__ == "__main__":
    unittest.main()
