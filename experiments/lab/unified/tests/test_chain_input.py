from contextlib import redirect_stdout
from io import StringIO
from itertools import pairwise
import json
import unittest
from unittest.mock import patch

from unified.protocols.chain import chain
from unified.protocols.copilot import PAGE, dataset, requests, wave
from unified.run import main, matrix
from unified.protocols.trial import workload


class ChainInput(unittest.TestCase):
    def test_single_candidate_never_injects_controls(self):
        for tiers in (None, ["tight"]):
            specs = list(matrix("sglang", [64, 128, 256], ["test1"], ["candidate"], 1, 0, tiers=tiers))
            self.assertEqual([(r["size"], r["policy"]) for r in specs],
                             [(n, "candidate") for n in (64, 128, 256)])

    def test_first_pass_stops_after_one_matched_set(self):
        args = ["unified.run", "--backend", "sglang", "--chain", "--reclaim", "lru",
                "--first-pass", "--dry-run", "--output", "unused"]
        output = StringIO()
        with patch("sys.argv", args), redirect_stdout(output):
            main()
        rows = json.loads(output.getvalue())
        self.assertEqual(len(rows), 15)
        self.assertEqual({(r["size"], r["policy"]) for r in rows},
                         {(size, policy) for size in (64, 128, 256) for policy in
                          ("Ours", "MDD", "Native", "TripleKV", "CacheWise")})
        for r in rows:
            self.assertEqual((r["pack"], r["tier"], r["repeat"], r["max_running"], r["admission"],
                              r["reclaim"], r["respect_order"]),
                             ("test1", "tight", 0, 16, "ready", "lru", r["policy"] == "Ours"))

    def test_frozen_calibration_only_changes_public_estimates(self):
        spec = dict(pack="test1", size=2, tier="tight")
        raw = workload(spec)
        current = workload(dict(spec, profile=dict(page_us=5000, hold_us=600000)))
        self.assertEqual(current["page_us"], 5000)
        for original, row in zip(raw["sessions"], current["sessions"], strict=True):
            self.assertEqual(row, dict(original, estimate=600000))
        self.assertEqual(workload(dict(spec, profile=dict(page_us=5000, hold_us=600000))), current)

    def test_local_rotation(self):
        methods = ["Ours", "MDD", "Native", "TripleKV", "CacheWise"]
        axes = ("sglang", [64, 128, 256], ["test1", "test2"], methods, 3, 0)
        specs = list(matrix(*axes, tiers=["tight", "loose"]))
        keys = {(s["pack"], s["size"], s["tier"], s["policy"], s["repeat"]) for s in specs}
        self.assertEqual(len(keys), 180)
        self.assertEqual(len(specs), len(keys))
        self.assertEqual([s["policy"] for s in specs[:2]], ["Ours", "Native"])
        self.assertEqual(sum(s["size"] * 6 for s in specs), 161280)
        self.assertEqual(list(matrix(*axes, pilot=True, tiers=["tight"])), specs[:2])
        self.assertEqual([s["size"] for s in specs[:15]], [64] * 5 + [128] * 5 + [256] * 5)
        self.assertTrue(all((s["pack"], s["tier"], s["repeat"]) == ("test1", "tight", 0)
                            for s in specs[:15]))
        self.assertEqual([s["repeat"] for s in specs], [0] * 60 + [1] * 60 + [2] * 60)
        for size in (64, 128, 256):
            for pack in ("test1", "test2"):
                for rep in range(3):
                    order = [s["policy"] for s in specs if (s["size"], s["pack"], s["repeat"])
                             == (size, pack, rep)]
                    self.assertEqual(order[:5], order[5:][::-1])

    def test_exact_reuse_including_shrink_and_regrowth(self):
        records = [dict(n_pages=n * 64, gap_us=i, use_us=42, u_hat_us=33)
                   for i, n in enumerate((2, 9, 5, 9, 9, 20))]
        with patch.dict(dataset(), {"cal": [dict(session_id="a", records=records)]}):
            group = chain("cal", 1, "tight")
        row, = group["sessions"]
        self.assertEqual(row["targets"], [4, 9, 5, 9, 9, 16])
        self.assertEqual(row["gaps"], list(range(6)))
        self.assertNotIn("use_us", row)
        self.assertNotIn("u_hat_us", row)
        calls = row["inputs"]
        self.assertEqual([len(c) for c in calls], [n * PAGE + 8 for n in (4, 9, 9, 9, 9, 16, 16)])
        self.assertEqual(len({t for c in calls for t in c[-8:]}), 56)
        for (prev, curr), pages in zip(pairwise(calls), row["targets"], strict=True):
            end = pages * PAGE
            self.assertEqual(prev[:end], curr[:end])
            self.assertNotEqual(prev[end], curr[end])
        self.assertNotEqual(calls[1][5 * PAGE], calls[3][5 * PAGE])  # old branch not reused

    def test_frozen_geometry_and_scheduler_boundary(self):
        small = chain("test1", 64, "tight")
        big = chain("test1", 128, "loose")
        self.assertEqual(small["sessions"], big["sessions"][:64])
        self.assertEqual((small["gpu"], big["gpu"], small["host"], big["host"]), (160, 160, 320, 640))
        self.assertEqual(small["turns"], 6)
        self.assertEqual(requests(small), requests(wave("test1", 64)))
        for row in small["sessions"]:
            self.assertEqual(row["inputs"][0][:-8], row["prefix"])
            self.assertEqual(row["targets"][0], row["pages"])
            self.assertEqual(row["gaps"][0], row["due"])

    def test_invalid_input(self):
        self.assertRaises(ValueError, chain, "cal", 0, "tight")
        self.assertRaises(ValueError, chain, "cal", 1, "unspecified")
        malformed = dict(session_id="a", records=[dict(n_pages=128, gap_us=1)])
        with patch.dict(dataset(), {"cal": [malformed]}):
            self.assertRaises(ValueError, chain, "cal", 1, "tight")
