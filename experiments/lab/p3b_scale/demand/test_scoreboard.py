"""The two sides can have identical counts but different ready sessions."""
import unittest

from p3b_scale.demand import scoreboard


class ScoreboardTest(unittest.TestCase):
    def test_same_counts_different_sessions(self):
        row = dict(initial_missing="2", cold_milestones='{"0":"confirmed","3":"no_submit"}')
        replay = dict(cpu_cold_ready_sessions="[3]", cpu_cold_ready_by_due="1")
        self.assertEqual(scoreboard.matched_progress(row, replay), ["1", "1", "0", "0", "0", "0", "0"])
        for sessions in ("[3,3]", "[2]", "[]"):
            with self.assertRaises(ValueError):
                scoreboard.matched_progress(row, dict(replay, cpu_cold_ready_sessions=sessions))
