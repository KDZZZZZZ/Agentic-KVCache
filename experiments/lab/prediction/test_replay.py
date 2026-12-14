import unittest
from unittest.mock import patch

from . import external, replay
from .__main__ import MAIN, controls, expand

e = replay.e
Turn = e.simulator.Turn


class PredictionTest(unittest.TestCase):
    def test_zero_noise_preserves_every_event(self):
        seq = [[Turn(5 + (i + j) % 3, (1 + i + j) * 11, 18, 15 + i) for j in range(6)]
               for i in range(6)]
        clean = [[(t.gap, t.estimate) for t in turns] for turns in seq]
        for name in MAIN:
            with self.subTest(name=name):
                opts = dict(batch=16, mode="soft", profile="paired", actions=True, trace_plans=True)
                a = e.simulator.simulate(seq, 14, 3, name, **opts)
                b = replay.simulator().simulate(seq, 14, 3, name, forecasts=clean, **opts)
                self.assertEqual(a["events"], b["events"])
                self.assertEqual(a["J_us"], b["J_us"])

    def test_only_estimates_are_visible_and_truth_sets_deadlines(self):
        seq = [[Turn(2, 30, 70, 50), Turn(3, 80, 250, 220)], [Turn(2, 40, 5, 120)]]
        forecasts = [[(15, 35), (70, 220)], [(129, 43)]]
        result = replay.simulator().simulate(seq, 4, 2, "Ours", batch=16, profile="paired", mode="soft",
                                             forecasts=forecasts, actions=True, trace_plans=True)
        events = result["events"]
        self.assertEqual(events[0]["jobs"], [(2, 2, 15, 35), (2, 2, 129, 43)])
        self.assertEqual([r["due"] for r in events if r["event"] == "resume"], [30, 40, 160])
        self.assertEqual([r["at"] for r in events if r["event"] == "release"], [80, 160, 382])
        self.assertEqual(result["J_us"], 2)  # one missing page after the other holder releases
        self.assertEqual(next(r["jobs"] for r in events if r["event"] == "plan" and r["at"] == 80),
                         [(3, 2, 70, 220)])

    def test_expired_prediction_does_not_trigger_a_real_return(self):
        seq = [[Turn(2, 100, 50, 5)], [Turn(2, 10, 2, 1), Turn(2, 200, 2, 1)]]
        out = replay.simulator().simulate(seq, 4, 1, "Ours", profile="paired", mode="soft", actions=True,
                                          forecasts=[[(4, 60)], [(80, 12), (200, 2)]], trace_plans=True)
        plans = [r["jobs"] for r in out["events"] if r["event"] == "plan"]
        self.assertEqual(plans[1][0], (2, 2, 1, 60))
        self.assertEqual([r["at"] for r in out["events"] if r["event"] == "resume"], [10, 100, 211])

    def test_bias_and_paired_randomness(self):
        self.assertEqual(replay.estimate(100, -50, 0, "a"), 50)
        self.assertEqual(replay.estimate(100, 50, 0, "a"), 150)
        self.assertEqual(replay.estimate(0, 100, 43, "a"), 0)
        a = replay.estimate(1_000_000, 25, 17, "a")
        b = replay.estimate(1_000_000, 50, 17, "a")
        self.assertEqual(2 * (a - 1_000_000), b - 1_000_000)
        self.assertLessEqual(abs(a - 1_000_000), 250_000)

    def test_continuum_waits_for_demand_after_early_forecast(self):
        seq = [[Turn(4, 1_000_000, 30, 5)]]
        sim = replay.simulator()
        options = dict(initial=[0], profile="paired", mode="soft", actions=True)
        with patch.object(sim, "PaperState", external.DemandOnly):
            out = sim.simulate(seq, 4, 1, "Continuum", forecasts=[[(1, 30)]], **options)
            clean = sim.simulate(seq, 4, 1, "Continuum", forecasts=[[(1_000_000, 30)]], **options)
        original = e.simulator.simulate(seq, 4, 1, "Continuum", **options)
        self.assertEqual(clean["events"], original["events"])
        self.assertEqual(out["events"], original["events"])
        self.assertEqual(out["events"][0]["at"], 1_000_000)
        self.assertEqual(out["J_us"], 4)

    def test_unchanged_controls_and_common_noise(self):
        tasks, entries = expand({}, ["clean", "return-50", "joint-50", "hold-50"])
        self.assertEqual(len({r["condition"] for r in entries}), 18)
        self.assertEqual(len(set(controls()) & tasks.keys()), 198)
        for case in {r["condition"] for r in entries}:
            selected = [r for r in entries if r["condition"] == case and r["seed"] == 17]
            ids = {(r["scenario"], r["method"]): r["record"] for r in selected}
            digests = {tasks[ids["return-50", name]][0]["prediction"]["forecast_sha256"]
                       for name in MAIN if name != "A"}
            self.assertEqual(len(digests), 1)
            for name in set(MAIN) - {"Ours", "MDD-Exact"}:
                self.assertEqual(ids["return-50", name], ids["joint-50", name])
            self.assertNotEqual(ids["return-50", "Ours"], ids["joint-50", "Ours"])
