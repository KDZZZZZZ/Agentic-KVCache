"""Regression checks on archived measurements. No planner or simulator calls."""
import csv
from pathlib import Path
import runpy
import unittest

reader = runpy.run_path(str(Path(__file__).with_name("whole.py")))


class WholeReport(unittest.TestCase):
    rows: dict[tuple, dict]

    @classmethod
    def setUpClass(cls):
        cls.rows = {(r["panel"], r["scenario"], r["dataset"], r["method"]): r
                    for r in reader["report"]()}

    def test_all_controls_against_original_summary(self):
        with (reader["BASE"] / "summary.csv").open(encoding="utf8") as stream:
            checked = 0
            for old in csv.DictReader(stream):
                row = self.rows[old["section"], old["scenario"], old["dataset"], old["method"]]
                for field in ("conditions", "seeds", "wait_s", "read_pages", "replans",
                              "recoveries", "mean_plan_ms", "partial_reads", "starts"):
                    self.assertEqual(str(row[field]), old[field], (old["method"], field))
                self.assertEqual(row["strict"], int(old["strict"] == "True"))
                checked += 1
        self.assertEqual(checked, 840)

    def test_cut_and_sensitivity(self):
        ref = reader["FIRST"] / "rf_cut/results/summary.csv"
        with ref.open(encoding="utf8") as stream:
            for old in csv.DictReader(stream):
                section, group = old["panel"], old["group"]
                if section == "cal" or (section == "256" and group not in ("ALL", "disjoint")):
                    continue
                if section == "P1e":
                    panel, scenario, data = section, group, "ALL"
                elif group == "disjoint":
                    panel, scenario, data = "256-disjoint", "original", "ALL"
                else:
                    panel, scenario, data = section, "original", group
                row = self.rows[panel, scenario, data, "RF-Cut"]
                self.assertEqual(row["wait_s"], float(old["total_s"]))
                if old["control"] in ("Ours", "MDD-Base"):
                    tag = "ours" if old["control"] == "Ours" else "mdd"
                    for field in ("wins", "ties", "losses"):
                        self.assertEqual(row[tag + "_" + field], int(old[field]))
        cut = self.rows["256", "original", "ALL", "RF-Cut"]
        self.assertGreater(cut["gain_ours_pct"], 0)
        self.assertLess(cut["gain_ours_drop_best_pct"], 0)
        self.assertEqual(self.rows["256-disjoint", "original", "ALL", "RF-Cut"]["conditions"], 63)
