"""Checks for the low-cost single-candidate quality screen."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import screen_static as screen
from policies import Decision


class ScreenStaticTests(unittest.TestCase):
    def test_builtin_reference_and_timing(self):
        with TemporaryDirectory() as root:
            folder = Path(root) / "ours"
            values = screen.measure("Ours", None, folder)
            self.assertEqual(json.loads(json.dumps(values)), values)
            self.assertEqual((values["hits"], values["total_F"]), (694, 152270))
            self.assertEqual(values["keep_mismatch"], 0)
            self.assertEqual(values["F128_us"], 8652466199)
            self.assertEqual(len(screen.validation.read(folder / "fresh.csv")), 900)
            timed = screen.validation.read(folder / "timing.csv")
            self.assertEqual([row["repeat"] for row in timed], ["1", "2", "3"])
            self.assertEqual(values["median_ms"], sorted(float(r["ms"]) for r in timed)[1])

    def test_order_only_plugin(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "Plain.py"
            path.write_text(
                "from policies import Decision\n"
                "def decide(jobs, cap, d):\n"
                "    n = len(jobs)\n"
                "    return Decision(tuple(range(n)), (0,)*n, (1,)*n)\n",
                encoding="utf8",
            )
            values = screen.measure("Plain", path, Path(root))
            self.assertGreater(values["keep_mismatch"], 0)
            self.assertEqual(values["delay_nonzero"], 900)

    def test_reject_invalid_decisions(self):
        jobs = ((2, 1, 0, 2), (1, 0, 3, 1))
        for order, keep, delay in [
            ((1, 1), (1, 0), (0, 0)),
            ((0, True), (1, 0), (0, 0)),
            ((0, 1), (0, 1), (0, 0)),
            ((0, 1), (1, 0), (0, -1)),
        ]:
            with self.subTest(order=order, keep=keep, delay=delay), self.assertRaises(ValueError):
                screen.checked_plan(jobs, 2, 1, Decision(order, keep, delay))

    def test_input_integrity(self):
        with patch.object(screen.validation, "FRESH_SHA256", "invalid"):
            with self.assertRaisesRegex(ValueError, "Unexpected fresh900"):
                next(screen.fresh("Ours", None))


if __name__ == "__main__":
    unittest.main()
