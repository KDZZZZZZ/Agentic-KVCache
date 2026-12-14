import unittest
from copy import deepcopy
from itertools import product

from unified.audit.paired import compare


class Paired(unittest.TestCase):
    def setUp(self):
        self.rows, self.runs = [], {}
        for name, i in product(("Ours", "MDD"), range(3)):
            key = f"{name}-{i}"
            spec = dict(backend="sglang", pack="test1", size=64, policy=name, repeat=i, tier="tight")
            self.runs[key] = dict(**spec, input="I", warm="W", outputs="O")
            ttft = ((75, 250, 125) if name == "Ours" else (100, 200, 200))[i]
            self.rows.append(dict(**spec, cohort="all", n=384, run=key, first_us=ttft, ready_us=15,
                                  stable_ready_us=20, admission_us=30, read_pages=5, reread_pages=1,
                                  timely_pages=0, dynamic_timely_pages=2))

    def test_ratio_of_sums_and_queue_after_last_ready(self):
        pair, = compare(self.rows[::-1], self.runs, ("Ours", "MDD"))
        self.assertEqual((pair["ours_ttft_us"], pair["base_ttft_us"]), (450, 500))
        self.assertEqual((pair["ours_gain_pct"], pair["ours_wins"], pair["pairs"]), (10, 2, 3))
        self.assertEqual((pair["ours_queue_us"], pair["ours_dynamic_timely_pages"]), (30, 6))

    def test_first_pass_is_separate_from_repeated_report(self):
        rows = [r for r in self.rows if r["repeat"] == 0]
        runs = {r["run"]: self.runs[r["run"]] for r in rows}
        methods = ("Ours", "MDD")
        single, = compare(rows, runs, methods, first_pass=True)
        self.assertEqual((single["pairs"], single["ours_gain_pct"], single["recoveries"]), (1, 25, 384))
        self.assertRaises(ValueError, compare, rows, runs, methods)
        self.assertRaises(ValueError, compare, self.rows, self.runs, methods, first_pass=True)
        self.assertRaises(ValueError, compare, rows[:-1], runs, methods, first_pass=True)

    def test_reject_unbalanced_or_unmatched_trials(self):
        for rows in (self.rows[:-1], self.rows * 2, self.rows[1:] + [self.rows[1]]):
            self.assertRaises(ValueError, compare, rows, self.runs, ("Ours", "MDD"))
        for field in ("input", "warm", "outputs", "repeat", "policy"):
            runs = deepcopy(self.runs)
            runs["MDD-1"][field] = "wrong"
            self.assertRaises(ValueError, compare, self.rows, runs, ("Ours", "MDD"))

    def test_cannot_mix_protocols_or_predecessor_rules(self):
        for r in self.rows:
            rule = dict(reclaim="lru", effective_reclaim="lru", respect_order=r["policy"] == "Ours")
            r.update(rule)
            self.runs[r["run"]].update(rule)
        pair, = compare(self.rows, self.runs, ("Ours", "MDD"))
        self.assertEqual(pair["reclaim"], "lru")
        for change in (dict(reclaim="plan"), dict(effective_reclaim="miss-lru"), dict(respect_order=False)):
            rows, runs = deepcopy(self.rows), deepcopy(self.runs)
            rows[0].update(change)
            runs[rows[0]["run"]].update(change)
            self.assertRaises(ValueError, compare, rows, runs, ("Ours", "MDD"))

    def test_historical_variants_cannot_replace_the_main_method(self):
        for r in self.rows:
            if r["policy"] == "Ours":
                r["policy"] = self.runs[r["run"]]["policy"] = "Ours-MDD-Evict"
        self.assertRaisesRegex(ValueError, "original Ours", compare, self.rows, self.runs, ("Ours-MDD-Evict", "MDD"))

    def test_reject_incomplete_restores_and_missing_ttft(self):
        for field, value in (("n", 383), ("first_us", ""), ("stable_ready_us", 40)):
            rows = deepcopy(self.rows)
            rows[1][field] = value
            self.assertRaises(ValueError, compare, rows, self.runs, ("Ours", "MDD"))
