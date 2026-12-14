"""Synthetic pack-level checks for the P1 perturbation report."""

import unittest

from prediction.report import summarize


def trials() -> list[dict]:
    rows = []
    for scenario, seed, ours, mdd in (
        ("clean", 0, (10, 30), (15, 35)),
        ("noise", 1, (5, 15), (10, 15)),
        ("noise", 2, (30, 50), (20, 80)),
    ):
        for i, dataset in enumerate(("Copilot", "TraceLabXL")):
            for method, wait in (
                ("Ours", ours[i]), ("MDD-Base", mdd[i]), ("MDD-Exact", 0), ("Other", 10)
            ):
                rows.append(dict(
                    dataset=dataset, pack="test1", n=128, recoveries=768, speed_x=1.0,
                    cap_x=(0.75, 1.0)[i], condition=str(i), method=method,
                    scenario=scenario, seed=seed, J_us=wait,
                ))
    return rows


class ReportTests(unittest.TestCase):
    def test_seed_totals_and_pack_comparisons(self) -> None:
        rows = trials()
        report = summarize(rows)
        self.assertEqual(report, summarize(rows[::-1]))
        groups = {(r["scenario"], r["dataset"], r["cap_x"], r["method"]): r for r in report}
        self.assertEqual(len(groups), 7 * 2 * 4)
        self.assertEqual(len(groups), len(report))
        r = groups["noise", "ALL", "ALL", "Ours"]
        self.assertEqual((r["cases"], r["seeds"]), (2, 2))
        self.assertEqual((r["mean_J_us"], r["min_J_us"], r["max_J_us"]), (50, 20, 80))
        self.assertEqual((r["wins"], r["ties"], r["losses"]), (2, 1, 1))
        self.assertAlmostEqual(r["delta_vs_clean_pct"], 25)
        self.assertAlmostEqual(r["gain_vs_mdd_pct"], 20)
        self.assertAlmostEqual(groups["noise", "ALL", "ALL", "Other"]["gain_vs_ours_pct"], 60)
        self.assertEqual(groups["noise", "Copilot", "ALL", "Ours"]["mean_J_us"], 17.5)
        self.assertEqual(groups["clean", "ALL", 1.0, "Ours"]["mean_J_us"], 30)

    def test_zero_denominators(self) -> None:
        rows = [dict(r, J_us=0) for r in trials()]
        for r in summarize(rows):
            for key in ("delta_vs_clean_pct", "gain_vs_mdd_pct", "gain_vs_ours_pct"):
                self.assertIsNone(r[key])
            self.assertEqual(r["ties"], r["cases"] * r["seeds"])

    def test_invalid_matrix(self) -> None:
        rows = trials()
        for invalid in (
            [], rows[8:], rows[1:], rows[:-1], rows + rows[:1],
            [r for r in rows if r["method"] != "MDD-Exact"],
            [r for r in rows if r["condition"] != "1" or r["seed"] != 2],
        ):
            with self.subTest(length=len(invalid)), self.assertRaises(ValueError):
                summarize(invalid)

    def test_invalid_row(self) -> None:
        rows = trials()
        for change in (
            dict(J_us=-1), dict(J_us=float("nan")), dict(J_us=float("inf")),
            dict(seed=1), dict(pack="test2"), dict(recoveries=767), dict(condition="extra"),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                summarize([dict(rows[0], **change), *rows[1:]])
