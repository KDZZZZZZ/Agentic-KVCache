"""Verify selection reporting without measuring any algorithm."""
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import screening  # noqa: E402


class ScreeningTest(unittest.TestCase):
    def test_pairing_requires_complete_matching_keys(self):
        ref = dict.fromkeys(range(18), 10)
        self.assertEqual(screening.compare(ref | {0: 7, 1: 14}, ref),
                         (-0.555556, 1, 16, 1, 0.000004))
        with self.assertRaises(ValueError):
            screening.compare(dict.fromkeys(range(1, 19), 10), ref)

    def test_controls_and_unmeasured_fields(self):
        rows = {r["method"]: r for r in screening.inventory()}
        self.assertEqual(rows["Ours"]["fresh_hits"], 694)
        self.assertEqual(rows["Rank-Frontier"]["ties_ours"], 18)
        self.assertIsNone(rows["MDD-Base"]["fresh_hits"])
        self.assertEqual(rows["MDD-Base"]["gain_mdd_pct"], 0)
        self.assertEqual(rows["MDD-Exact"]["fresh_hits"], 261)
        self.assertIsNone(rows["MDD-Exact"]["cal_wait_s"])
        self.assertLess(rows["RF-Cut"]["gain_ours_pct"], 0)

    def test_p2_scope_and_sign(self):
        rows = screening.mechanisms()
        self.assertEqual(len(rows), 20)
        fixed = next(r for r in rows if r["panel"] == "P2a 同序驻留")
        self.assertEqual((fixed["conditions"], fixed["wins"], fixed["ties"], fixed["losses"]), (1944, 476, 1468, 0))
        self.assertEqual(fixed["gain_pct"], 1.084831)
        self.assertEqual(sum(r["conditions"] == 1560 for r in rows), 9)
        result = next(r for r in rows if r["control"] == "NoProtection")
        self.assertEqual((result["subject"], result["conditions"]), ("Ours", 260))
        self.assertEqual((result["wins"], result["ties"], result["losses"]), (71, 186, 3))
        self.assertGreater(result["gain_pct"], 0)


if __name__ == "__main__":
    unittest.main()
