"""Differential checks against the P1 paired soft single-turn simulator."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import methods
from p3b_scale.demand.global_plan import choose
import simulator


class GlobalPlanTest(unittest.TestCase):
    def test_opening_and_first_read_match_simulator(self):
        # Both plans put the short hint first. Only MDD promotes the demand.
        jobs = [(5, 0, 0, 20), (1, 0, 1, 20)]
        sids = ["long", "short"]
        ids = list(reversed(sids))
        for policy, expected in (("Ours", "short"), ("MDD-Base", "long")):
            with self.subTest(policy=policy):
                traces = [[simulator.Turn(n, due, use, use)] for n, _, due, use in jobs]
                result = simulator.simulate(traces, 6, 1, policy, profile="paired", mode="soft",
                                            batch=16, initial=[0, 0], actions=True, trace_plans=True)
                first = next(e for e in result["events"] if e["event"] == "plan")
                read = next(e for e in result["events"] if e["event"] == "read_start")
                opening = [sids[i] for i in first["order"]] if policy == "MDD-Base" else None
                order, keep, full = choose(methods.decide, policy, sids, first["jobs"], first["cap"],
                                           1, ids, [False, True], opening)
                self.assertEqual(full, first["order"])
                self.assertEqual(keep, list(first["keep"]))
                self.assertEqual(ids[order[0]], sids[read["i"]])
                self.assertEqual(ids[order[0]], expected)

    def test_non_executable_prefix_changes_the_choice_and_keeps_its_pages(self):
        jobs = [(1, 0, 0, 5), (1, 0, 1, 1), (4, 1, 1, 1)]
        self.assertEqual(methods.decide("Ours", jobs[:2], 4, 1).order, (1, 0))
        observed = Mock(wraps=methods.decide)
        result = choose(observed, "Ours", ["a", "b", "c"], jobs, 4, 1, ["b", "a"], [False, True], None)
        observed.assert_called_once_with("Ours", jobs, 4, 1)
        self.assertEqual(result, ([1, 0], [0, 0, 1], [0, 1, 2]))

    def test_mdd_filters_retired_appends_new_then_promotes_consumers(self):
        sids = ["new1", "b", "a", "new2", "blocked"]
        jobs = [(1, 0, 0, 2)] * len(sids)
        ids = ["new2", "new1", "b", "a"]
        planner = Mock(side_effect=AssertionError("No dynamic MDD replan"))
        result = choose(planner, "MDD-Base", sids, jobs, 4, 1, ids, [True, False, True, False],
                        ["retired", "a", "blocked", "b"])
        self.assertEqual(result, ([2, 0, 3, 1], [0] * 5, [2, 4, 1, 0, 3]))
        self.assertEqual(choose(planner, "MDD-Base", sids, jobs, 4, 1, ids, [False] * 4, [])[0],
                         [1, 2, 3, 0])

    def test_no_operations_still_returns_full_retention(self):
        self.assertEqual(choose(methods.decide, "Ours", ["x"], [(1, 1, 2, 3)], 1, 1, [], [], None),
                         ([], [1], [0]))
        self.assertEqual(choose(methods.decide, "MDD-Base", [], [], 1, 1, [], [], ["gone"]),
                         ([], [], []))

    def test_reject_ambiguous_projection(self):
        for sids, ids, flags, opening in [
            (["x", "x"], ["x"], [True], ["x"]), (["x"], ["x", "x"], [True, True], ["x"]),
            (["x"], ["y"], [True], ["x"]), (["x"], ["x"], [], ["x"]),
            (["x"], ["x"], [1], ["x"]), (["x"], ["x"], [True], None),
            (["x"], ["x"], [True], ["x", "x"]),
        ]:
            with self.subTest(sids=sids, ids=ids, flags=flags, opening=opening), self.assertRaises(ValueError):
                choose(methods.decide, "MDD-Base", sids, [(1, 0, 0, 1)] * len(sids), 1, 1, ids, flags, opening)
        for plan in [SimpleNamespace(order=[1], keep=[0]), SimpleNamespace(order=[0], keep=[1])]:
            with self.assertRaises(ValueError):
                choose(Mock(return_value=plan), "Ours", ["x"], [(1, 0, 0, 1)], 1, 1, ["x"], [True], None)


if __name__ == "__main__":
    unittest.main()
