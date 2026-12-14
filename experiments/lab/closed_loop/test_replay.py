"""Run with python -B -m unittest discover -s closed_loop from experiments/lab."""

import unittest

import replay


class TestReplay(unittest.TestCase):
    def test_pairing(self):
        data = replay.holdout("all")
        self.assertEqual(len(data), 665)
        losses = [(c, r) for c, _, r in data if r["best_us"] < r["ours_us"]]
        self.assertEqual(len(losses), 22)
        worst = max(losses, key=lambda t: t[1]["ours_us"] - t[1]["best_us"])
        self.assertEqual((worst[0]["capacity"], worst[0]["delta"]), (78267, 17592))
        self.assertEqual((worst[1]["ours_us"], worst[1]["best_us"]), (2878175888, 2566129207))
        self.assertEqual(sum(c["panel"] in ("P1c", "P1d") for c, _, _ in data), 260)

    def test_calibration(self):
        refs = list(replay.calibration())
        self.assertEqual(len(refs), 18)
        self.assertEqual({c["pack"] for c, _, _ in refs}, {"cal"})
        self.assertEqual({r["best_us"] for _, _, r in refs}, {""})

    def test_ablations(self):
        variants = replay.VARIANTS
        for name in ("NoPriority", "NoHold", "NoGrowth", "NoProtectionOnly"):
            self.assertEqual(len(variants[name].items() - variants["Feedback"].items()), 1)
        for name in ("PlanProtected", "PlanUnprotected", "DemandProtected", "DemandUnprotected"):
            cfg = variants[name]
            self.assertEqual(cfg["respect_order"], name.endswith("Protected"))
            self.assertEqual(cfg["demand_priority"], "plan" if name.startswith("Plan") else "demand")
            self.assertFalse(cfg["growth_admission"] or cfg["adaptive_hold"])

    def test_ties_and_regressions(self):
        rows = [dict(method="x", dataset="a", panel="P1b", plan_cpu_ms=0.8,
                     replay_wall_ms=1.0, replans=1, J_us=j, ours_us=5, mdd_us=4, best_us=0)
                for j in (0, 5, 7)]
        overall = [r for r in replay.summarize(rows) if r["axis"] == "all"]
        self.assertEqual([r["losses"] for r in overall], [1, 2, 2])
        self.assertEqual([r["wins"] for r in overall], [1, 1, 0])
        self.assertEqual([r["ties"] for r in overall], [1, 0, 1])
        self.assertEqual([r["reduction_pct"] for r in overall], [20, 0, ""])
        self.assertEqual([r["gross_extra_us"] for r in overall], [2, 4, 12])


if __name__ == "__main__":
    unittest.main()
