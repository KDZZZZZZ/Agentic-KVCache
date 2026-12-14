"""Regression checks against one existing formal P1d condition."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from candidate_eval import score  # noqa: E402


class CandidatePairing(unittest.TestCase):
    def setUp(self):
        prior, _ = score.read("p1d", score.PANELS["p1d"][0])
        self.base = [r for r in prior if r["condition"] == prior[0]["condition"]]
        ours = next(r for r in self.base if r["method"] == "Ours")
        self.rows = [r.copy() for r in self.base] + [dict(ours, method=m) for m in score.CANDIDATES]

    def test_timings_may_vary(self):
        self.rows[0]["plan_cpu_ms"] = "42"
        self.assertEqual(len(score.paired(self.rows, self.base, 1)), 21)

    def test_no_substitution_or_missing_conditions(self):
        for rows in (self.rows[:-1], self.rows + self.rows[-1:], self.rows[:-1] + [self.rows[0]]):
            with self.assertRaisesRegex(ValueError, "pairing"):
                score.paired(rows, self.base, 1)

    def test_control_changes_are_rejected(self):
        self.rows[0]["record"] = "different"
        with self.assertRaisesRegex(ValueError, "control"):
            score.paired(self.rows, self.base, 1)

    def test_candidates_use_six_turns_and_same_execution(self):
        for field, value in (("recoveries", "767"), ("pack", "cal"), ("protect", "False")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                score.paired([*self.rows[:-1], dict(self.rows[-1], **{field: value})], self.base, 1)
