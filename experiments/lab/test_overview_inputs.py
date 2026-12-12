"""P1 comparisons must be paired on the new holdout files, excluding calibration."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

# Historical analyses also have an unqualified module named overview.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab import overview as o  # noqa: E402


class InputCoverage(unittest.TestCase):
    def test_frozen_pool_and_actual_coverage(self):
        tables = {p: o.read(p) for p in o.PANELS if p.startswith("P1")}
        rows = o.coverage(tables)
        self.assertEqual(len(rows), 12)
        for r in rows:
            self.assertEqual(r["sessions_used"], {"P1a": 36, "P1b": 60, "P1c": 192, "P1d": 384}[r["panel"]])
            self.assertEqual(r["test_pool"], {"Copilot": 3072, "FreeInferenceXL": 385,
                                              "TraceLabXL": 564}[r["dataset"]])
        self.assertEqual(sum(r["conditions"] for r in rows), 81 + 324 + 197 + 63)

    def test_calibration_is_not_a_test_pack(self):
        bad = {("Copilot", "cal", 128, 0.5, 1.0): {"Ours": 0}}
        with self.assertRaisesRegex(ValueError, "holdout"):
            o.coverage({"P1d": bad})

    def test_history_cannot_be_substituted_for_frozen_inputs(self):
        original = o.matrix.read

        def swapped(path):
            item = original(path)
            if path.name == "manifest.json":
                item["inputs"] = {"archive": "other"}
            return item

        with patch.object(o.matrix, "read", side_effect=swapped):
            with self.assertRaisesRegex(ValueError, "source"):
                o.coverage({"P1a": {}})
