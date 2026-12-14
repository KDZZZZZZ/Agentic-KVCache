"""Pairing, scale and eligibility tests for the RF report."""

from copy import deepcopy
import unittest

from score_p1 import CHECK, NAME, e, group_rows, summarize


def case(cost, mdd, other):
    group = {}
    for name in (NAME, "Ours", *e.EXTERNAL):
        value = cost if name in (NAME, "Ours") else mdd if name == "MDD-Base" else other
        group[name] = {
            **dict.fromkeys(CHECK, "0"),
            "J_us": str(value),
            "method": name,
            "replans": "4",
            "recoveries": "12",
            "turn": "0",
            "n": "2",
            "dataset": "Copilot",
            "condition": "1",
        }
    return group


class ScoreTests(unittest.TestCase):
    def test_fixed_is_not_best_per_case(self):
        groups = {(0, "a"): case(4, 6, 3), (0, "b"): case(8, 8, 20)}
        ours, fixed, per_case = summarize("P1d", "original", "ALL", groups)
        self.assertEqual((fixed["control"], fixed["mean_control_us"]), ("MDD-Base", 14))
        self.assertEqual((ours["ties"], ours["differing_ours_metrics"]), (2, 0))
        self.assertEqual(
            (per_case["wins"], per_case["ties"], per_case["losses"]), (0, 1, 1)
        )
        self.assertEqual(per_case["mean_control_us"], 11)
        self.assertGreater(fixed["reduction_pct"], 0)
        self.assertLess(per_case["reduction_pct"], 0)

    def test_seed_means_and_zero_denominator(self):
        samples = {(17, "a"): case(5, 0, 1), (43, "a"): case(11, 0, 4)}
        _, fixed, _ = summarize("P1e", "noise", "ALL", samples)
        self.assertEqual(
            (fixed["mean_total_us"], fixed["seeds"], fixed["conditions"]), (8, 2, 1)
        )
        self.assertEqual(fixed["reduction_pct"], "")

    def test_reject_incomplete_or_unmatched_cases(self):
        items = list(case(8, 9, 12).values())
        for changes in (items[:-1], items + items[:1], []):
            with self.assertRaises(ValueError):
                list(group_rows("P1d", changes, 1, {"original": (0,)}))
        bad = deepcopy(items)
        bad[0]["recoveries"] = "11"
        with self.assertRaisesRegex(ValueError, "lost recoveries"):
            list(group_rows("P1d", bad, 1, {"original": (0,)}))
        with self.assertRaisesRegex(ValueError, "wrong seeds"):
            list(group_rows("P1e", items, 1, {"original": (43,)}))
