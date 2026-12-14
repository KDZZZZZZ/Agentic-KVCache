"""Hand-constructed global rank events independent of the online projection code."""
from copy import deepcopy
import json
import unittest

import methods
from p3b_scale.demand.check_global import replay


def fixture():
    jobs = [[1, 1, 1, 10], [3, 2, 20, 10], [1, 0, 0, 10], [2, 0, 0, 10]]
    whole = dict(sids=["a", "b", "c", "d"], jobs=jobs, initial=["gone", "b", "d"],
                 order=[0, 2, 3, 1], keep=[1, 2, 0, 0], demand=[True, False, True])
    return dict(policy="Ours", ids=[21, 22, 23], sids=["d", "b", "c"],
                jobs=deepcopy([jobs[3], jobs[1], jobs[2]]), order=[2, 0, 1], keep=[0, 2, 0],
                ordered_sids=["c", "d", "b"], residual_only=[21], delta=5, elapsed_ns=30,
                free=3, capacity=6, pool=8, global_plan=whole)


class GlobalReplayTest(unittest.TestCase):
    def test_non_executable_hot_pages_and_new_sessions(self):
        rank = fixture()
        result = replay(rank, "Ours", 5, methods.decide)
        self.assertEqual(json.loads(result["ours_order"]), [2, 0, 1])
        self.assertEqual(json.loads(result["mdd_order"]), [0, 2, 1])
        self.assertEqual((result["global_candidates"], result["future_candidates"]), (4, 2))
        for key in ("has_hot", "over_capacity", "has_residual_only", "projected_first",
                    "ours_mdd_head_diff", "ours_mdd_order_diff"):
            self.assertTrue(result[key])
        rank["global_plan"].update(order=[1, 3, 0, 2], keep=[0] * 4)
        rank.update(policy="MDD-Base", order=[0, 2, 1], keep=[0] * 3, ordered_sids=["d", "c", "b"])
        self.assertEqual(result, replay(rank, "MDD-Base", 5, methods.decide))
        rank["global_plan"].update(initial=[], order=[0, 1, 2, 3])
        rank.update(order=[2, 0, 1], ordered_sids=["c", "d", "b"])
        self.assertFalse(replay(rank, "MDD-Base", 5, methods.decide)["ours_mdd_order_diff"])

    def test_single_physical_candidate_outside_global_head(self):
        rank = fixture()
        rank["global_plan"].update(demand=[True])
        rank.update(ids=[21], sids=["d"], jobs=[rank["jobs"][0]], order=[0], keep=[0], ordered_sids=["d"])
        result = replay(rank, "Ours", 5, methods.decide)
        self.assertFalse(result["projected_first"])
        self.assertTrue(result["has_hot"])
        self.assertTrue(result["over_capacity"])
        self.assertFalse(result["ours_mdd_head_diff"])

    def test_only_mdd_promotes_demand(self):
        jobs = [[5, 0, 0, 20], [1, 0, 1, 20]]
        whole = dict(sids=["x", "y"], jobs=jobs, initial=["y", "x"], order=[1, 0],
                     keep=[0, 0], demand=[True, False])
        rank = dict(policy="Ours", ids=[7, 8], sids=["x", "y"], jobs=jobs, order=[1, 0],
                    keep=[0, 0], ordered_sids=["y", "x"], residual_only=[], delta=1, elapsed_ns=1,
                    free=6, capacity=6, pool=6, global_plan=whole)
        result = replay(rank, "Ours", 1, methods.decide)
        self.assertEqual(json.loads(result["ours_order"]), [1, 0])
        self.assertEqual(json.loads(result["mdd_order"]), [0, 1])
        rank.update(order=[0, 1], ordered_sids=["x", "y"])
        with self.assertRaisesRegex(ValueError, "Executable order"):
            replay(rank, "Ours", 1, methods.decide)
        rank.update(policy="MDD-Base")
        self.assertEqual(result, replay(rank, "MDD-Base", 1, methods.decide))

    def test_tampered_snapshot(self):
        for changes in [dict(ids=[21, 21, 22]), dict(sids=["d", "b", "x"]), dict(capacity=7),
                        dict(free=-1), dict(pool=5), dict(delta=3), dict(keep=[0, 1, 0]),
                        dict(order=[0, 2, 1]), dict(ordered_sids=["c", "b", "d"]), dict(residual_only=[100])]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replay(dict(fixture(), **changes), "Ours", 5, methods.decide)
        for changes in [dict(initial=None), dict(initial=["b", "b"]), dict(demand=[1, False, True]),
                        dict(demand=[True]), dict(sids=["a", "b", "b", "d"]), dict(order=[2, 0, 3, 1]),
                        dict(keep=[0, 2, 0, 0])]:
            rank = fixture()
            rank["global_plan"].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replay(rank, "Ours", 5, methods.decide)
        rank = fixture()
        rank["jobs"][1][2] += 1
        with self.assertRaisesRegex(ValueError, "Read outside"):
            replay(rank, "Ours", 5, methods.decide)
