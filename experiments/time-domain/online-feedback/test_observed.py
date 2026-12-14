"""The decision input cannot distinguish unrevealed return times or use lengths."""

import unittest
from unittest.mock import patch

from observed_returns import e, observed_simulator, remaining
from crossfit import conditional_gap


class ObservedTests(unittest.TestCase):
    def test_only_surviving_training_gaps_enter_residual_median(self):
        training = [[e.simulator.Turn(1, gap, 4, 4) for gap in (3, 5, 8)]]
        forecast = conditional_gap(training)
        self.assertEqual(forecast(False, 0, None, 5, 2), 5)
        self.assertEqual(forecast(False, 3, None, 5, 2), 4)
        self.assertEqual(forecast(False, 5, None, 5, 2), 3)
        self.assertEqual(forecast(True, 3, None, 5, 2), 0)
        self.assertEqual(forecast(False, 8, 15, 5, 2), 7)
        self.assertEqual(forecast(False, 8, 15, 500, 2), 7)

    def test_forecast(self):
        self.assertEqual(remaining(False, 0, None, 8, 2), 16)
        self.assertEqual(remaining(False, 1, 6, 8, 2), 5)
        self.assertEqual(remaining(False, 10, 6, 8, 2), 2)
        self.assertEqual(remaining(True, 1, 6, 8, 2), 0)

    def test_hidden_values_do_not_reach_planner(self):
        sim = observed_simulator()
        for gap, use in ((4, 3), (10, 17)):
            seen = []

            def choose(policy, jobs, capacity, delta):
                seen.append(tuple(jobs))
                return e.methods.decide(policy, jobs, capacity, delta)

            seq = [[e.simulator.Turn(1, gap, 2, use), e.simulator.Turn(1, 30, 5, 1)]]
            with patch.object(e.simulator, "decide", choose):
                out = sim(
                    seq,
                    1,
                    1,
                    "Ours",
                    batch=16,
                    initial=[0],
                    mode="soft",
                    profile="paired",
                )
            self.assertEqual(seen, [((1, 0, 1, 2),), ((1, 1, gap, 5),)])
            self.assertEqual(out["J_us"], 0)


if __name__ == "__main__":
    unittest.main()
