"""Consistency checks on archived P1 weights, seed pairings and control totals."""
import csv
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest

p1 = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name("p1.py"))))


class P1Selection(unittest.TestCase):
    rows: dict[tuple, dict]

    @classmethod
    def setUpClass(cls):
        panels, _ = p1.load()
        cls.rows = {}
        for (panel, scenario), group in panels.items():
            rows = p1.summarize(panel, scenario, "ALL", group, panels["P1e", "clean"])
            for row in rows:
                cls.rows[panel, scenario, row["method"]] = row

    def test_complete_methods_only(self):
        names = {m for panel, _, m in self.rows if panel == "P1a-d"}
        self.assertEqual(len(names), 39)
        self.assertNotIn("MDD-Guard", names)
        self.assertNotIn("RF-Cut", names)
        for name in names:
            row = self.rows["P1a-d", "original", name]
            self.assertEqual(row["conditions"], 665)
            self.assertEqual(row["recoveries"], 115512)
            self.assertAlmostEqual(row["total_s"], sum(
                self.rows[panel, "original", name]["total_s"] for panel in p1.PANELS), places=5)

    def test_published_pairing(self):
        directory = p1.LAB.parent / "time-domain/first-action/results"
        for file in ("p1_scores.csv", "p1_single_track.csv"):
            with (directory / file).open(encoding="utf8", newline="") as f:
                for old in csv.DictReader(f):
                    if old["dataset"] != "ALL" or old["control"] == "best-per-case":
                        continue
                    for name, col in (("Rank-Frontier", "mean_total_us"), (old["control"], "mean_control_us")):
                        row = self.rows[old["panel"], old["scenario"], name]
                        self.assertAlmostEqual(row["total_s"], float(old[col]) / 1e6, places=5)

    def test_raw_pairs_and_seed_averages(self):
        for row in self.rows.values():
            for label in ("mdd", "ours"):
                counts = sum(row[f"{k}_{label}"] for k in ("wins", "ties", "losses"))
                self.assertEqual(counts, row["conditions"] * row["seeds"])
        rf = self.rows["P1e", "return-100", "Rank-Frontier"]
        self.assertEqual((rf["conditions"], rf["seeds"], rf["pairs"]), (18, 3, 54))
        self.assertEqual(rf["gain_mdd_pct"], 5.766971)
        self.assertEqual(rf["wins_mdd"], 15)
        self.assertLess(rf["gain_mdd_seed_min_pct"], rf["gain_mdd_seed_max_pct"])
        self.assertEqual(p1.gain(0, 0), "")

    def test_excluding_the_best_case(self):
        row = self.rows["P1a-d", "original", "Dynasearch-1T"]
        self.assertGreater(row["gain_ours_pct"], 0)
        self.assertLess(row["gain_ours_without_best_pct"], 0)
        self.assertEqual(self.rows["P1a-d", "original", "Rank-Frontier"]["ties_ours"], 665)


if __name__ == "__main__":
    unittest.main()
