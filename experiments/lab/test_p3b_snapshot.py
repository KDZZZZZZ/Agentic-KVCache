"""Offline checks of the initial-snapshot diagnostic."""
import unittest
from unittest.mock import patch

from p3b_scale import residency, snapshot_check


class OpeningChecks(unittest.TestCase):
    def test_bandwidth_witness_in_due_order(self):
        jobs = [(8, 5, 25, 1), (6, 4, 10, 1), (3, 3, 8, 1)]
        self.assertIsNone(snapshot_check.first_overload(jobs, 5))
        self.assertEqual(snapshot_check.first_overload(jobs + [(2, 0, 25, 1)], 5), (3, 7, 35, 25))

    def test_equal_warm_state_and_missing_details(self):
        stats = {"design_key": "d", "warm_sha256": "same"}
        first = dict(initial="missing", gap=2, total=64, cached=64, storage="yes",
                     full=True, prefetched=False, first=7, end=12, queue=4, output="ok")
        second = dict(first, cached=0, full=False, storage="unknown", first=10)
        with patch.object(residency, "requests", side_effect=[(stats, {"id": first}), (stats, {"id": second})]):
            rows = {r["dimension"]: r for r in residency.summarize(None, 1, "test")}
        self.assertEqual(rows["all"]["ours_minus_triple_first_us"], 3)
        self.assertEqual(rows["all"]["ours_missing_details"], 1)
        self.assertEqual(rows["storage_T_O"]["group"], "yes/unknown")
        self.assertEqual(rows["full_T_O"]["group"], "True/False")
        other = dict(second, gap=3)
        with patch.object(residency, "requests", side_effect=[(stats, {"id": first}), (stats, {"id": other})]):
            with self.assertRaisesRegex(ValueError, "Input mismatch"):
                list(residency.summarize(None, 1, "test"))
