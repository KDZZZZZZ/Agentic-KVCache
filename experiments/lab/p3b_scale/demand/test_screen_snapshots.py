"""Decision screening must distinguish full permutations from executable heads."""
from types import SimpleNamespace
import unittest

from p3b_scale.demand import screen_snapshots as screen
from p3b_scale.demand.test_check_global import fixture


class SnapshotScreenTest(unittest.TestCase):
    def test_owner_projection(self):
        case = screen.snapshot(dict(fixture(), event="p3b_rank"), 5)

        def candidate(order):
            return lambda *_: SimpleNamespace(order=order, keep=[1, 2, 0, 0], delay=[0] * 4)

        # Session 0 is not executable. Moving it alone cannot change the physical head.
        same = screen.compare([case], candidate([2, 0, 3, 1]))
        other = screen.compare([case], candidate([3, 0, 2, 1]))
        self.assertEqual((same["order_diff"], same["executable_head_diff"]), (1, 0))
        self.assertEqual(other["executable_head_diff"], 1)
        self.assertNotEqual(same["decisions_sha256"], other["decisions_sha256"])
        with self.assertRaisesRegex(ValueError, "Invalid plugin"):
            screen.compare([case], candidate([0, 0, 2, 3]))

    def test_client_without_executable_set(self):
        event = dict(fixture()["global_plan"], event="plan", policy="Ours", delay=[0] * 4, planning_cap=6)
        case = screen.snapshot(event, 5)
        result = screen.compare([case], lambda *_: SimpleNamespace(
            order=event["order"], keep=[1, 1, 0, 0], delay=[0, 1, 0, 0]))
        self.assertIsNone(result["executable_head_diff"])
        self.assertEqual((result["changed"], result["keep_diff"], result["delay_diff"]), (1, 1, 1))
        with self.assertRaisesRegex(ValueError, "diverged from P1"):
            screen.snapshot(dict(event, delay=[1] * 4), 5)

    def test_reject_non_aligned_or_corrupt_rank(self):
        event = dict(fixture(), event="p3b_rank")
        with self.assertRaisesRegex(ValueError, "Expected Ours"):
            screen.snapshot(dict(event, policy="MDD-Base"), 5)
        with self.assertRaisesRegex(ValueError, "Executable order"):
            screen.snapshot(dict(event, order=[1, 0, 2]), 5)
        del event["global_plan"]
        with self.assertRaisesRegex(ValueError, "full planning snapshot"):
            screen.snapshot(event, 5)
