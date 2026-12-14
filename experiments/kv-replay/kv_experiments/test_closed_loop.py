"""Independent regression tests for the opt-in paired soft controller."""

import random
import unittest
from unittest.mock import patch

import closed_loop as cl
import simulator
from policies import Decision
from simulator import Turn


class FeedbackTests(unittest.TestCase):
    def test_legacy_controls_match_event_by_event(self):
        rng = random.Random(519)
        for index in range(24):
            traces = [
                [Turn(rng.randint(1, 7), rng.randrange(16), rng.randrange(8), rng.randrange(11))
                 for _ in range(1 + index % 3)] for _ in range(5)
            ]
            for protect in (False, True):
                args = dict(traces=traces, capacity=11, delta=2, policy="Ours", batch=index % 4,
                            mode="soft", profile="paired", respect_order=protect,
                            actions=True, trace_plans=True)
                original = simulator.simulate(**args)
                current = cl.simulate(**args, demand_priority="plan" if protect else "demand")
                for name, value in original.items():
                    if name not in ("plan_cpu_ms", "replay_wall_ms", "plan_p95_us"):
                        self.assertEqual(value, current[name], (index, protect, name))

    def test_priority_and_protection_are_independent(self):
        traces = [[Turn(3, 10, 2, 2)], [Turn(3, 0, 2, 2)]]
        plan = Decision((0, 1), (0, 0), (0, 0))
        with patch.object(cl, "decide", return_value=plan):
            for protect in (False, True):
                for rule, expected in (("plan", 0), ("demand", 1)):
                    r = cl.simulate(traces, 6, 1, "Ours", initial=[0, 0], actions=True,
                                    demand_priority=rule, respect_order=protect)
                    self.assertEqual(next(a["i"] for a in r["events"] if a["event"] == "read_start"),
                                     expected)

    def test_single_page_crosses_pressure_threshold(self):
        traces = [[Turn(4, 10, 1, 1)], [Turn(1, 0, 1, 1)]]
        plan = Decision((0, 1), (0, 0), (0, 0))
        with patch.object(cl, "decide", return_value=plan):
            result = cl.simulate(traces, 16, 1, "Ours", initial=[0, 0], actions=True,
                                 demand_priority="adaptive", batch=1)
        reads = [(r["i"], r["pages"]) for r in result["events"] if r["event"] == "read_start"]
        self.assertEqual(reads[:2], [(0, 1), (1, 1)])

    def test_adaptive_compares_backlog_and_capacity(self):
        def select(capacity, refusals, hot):
            return cl.read_head([0, 1, 2], [3, 0, 0], 0, [4, 3, 2], hot, "adaptive",
                                capacity, {0, 1, 2}, [0, 0, 0], [0, 1, 2], refusals)

        self.assertEqual(select(40, 0, [0, 0, 0]), 1)
        self.assertEqual(select(40, 1, [0, 0, 0]), 0)
        self.assertEqual(select(10, 0, [0, 0, 0]), 0)
        self.assertEqual(select(40, 0, [3, 0, 0]), 0)

    def test_hold_uses_completed_history_and_elapsed_evidence_only(self):
        tracker = cl.HoldHistory(2)
        jobs = [(4, 0, 0, 10)]
        tracker.start(1, 0, 10)
        tracker.start(0, 0, 10)
        tracker.release(0, 100)
        self.assertEqual(tracker.correct(100, [0], jobs, 1), jobs)
        tracker.start(0, 100, 10)
        tracker.release(0, 160)
        self.assertEqual(tracker.correct(160, [0], jobs, 4), jobs)
        self.assertEqual(tracker.correct(160, [0], jobs, 1), [(4, 0, 0, 40)])
        tracker.release(1, 200)
        self.assertEqual(tracker.correct(200, [0], jobs, 1), jobs)

    def test_growth_requires_complete_swap_without_lane_interference(self):
        state = (0, [0, 1, 2], [5, 6, 3], [1, 4, 3], [1, 20, 11], 0, 1)
        self.assertEqual(cl.growth_drops(*state, lane=None), {1: 4})
        self.assertEqual(cl.growth_drops(*state, lane=(2, 1, 2)), {})
        self.assertEqual(cl.growth_drops(0, [0, 1], [6, 4], [1, 4], [1, 2], 0, 1, None), {})

    def test_growth_is_published_at_release(self):
        traces = [[Turn(2, 0, 1, 1), Turn(5, 1, 1, 1)], [Turn(5, 15, 1, 1)], [Turn(3, 20, 1, 1)]]
        for enabled, expected in ((False, 2), (True, 5)):
            r = cl.simulate(traces, 10, 1, "Ours", initial=[2, 5, 3], actions=True,
                            growth_admission=enabled)
            wait = next(a for a in r["events"] if a["event"] == "tool_wait")
            self.assertEqual((wait["at"], wait["resident"]), (1, expected))
            self.assertEqual(r["growth_admitted_pages"], expected - 2)
            self.assertLessEqual(r["peak_pages"], 10)

    def test_unknown_controls_rejected(self):
        with self.assertRaises(ValueError):
            cl.simulate([[Turn(1, 1, 1, 1)]], 1, 1, "Ours", demand_priority="unknown")
        with self.assertRaises(ValueError):
            cl.simulate([[Turn(1, 1, 1, 1)]], 1, 1, "MDD-Base", adaptive_hold=True)


if __name__ == "__main__":
    unittest.main()
