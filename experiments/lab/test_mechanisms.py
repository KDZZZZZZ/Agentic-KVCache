"""Regression checks for the controlled snapshot and resource diagnostics."""

import unittest
from itertools import permutations, product
from unittest.mock import patch

import mechanisms as m
import oracle


class MechanismTests(unittest.TestCase):
    def test_categories_and_fixed_heat_boundaries(self):
        cases = [
            ([(1, 1, 1, 2)], 1, "all_resident"),
            ([(1, 0, 0, 1)], 1, "individual_deadline_missed"),
            ([(1, 0, 1, 2), (1, 0, 1, 1)], 2, "shared_bandwidth_conflict"),
            ([(1, 1, 1, 5), (1, 0, 2, 1)], 1, "finite_capacity_conflict"),
            ([(1, 1, 1, 5), (1, 0, 2, 1)], 2, m.CERT),
        ]
        for jobs, cap, label in cases:
            frozen = jobs.copy()
            self.assertEqual(m.classify(jobs, cap, 1)["label"], label)
            edge = m.boundary(jobs, cap, 1)
            self.assertEqual(jobs, frozen)
            if label == "finite_capacity_conflict":
                self.assertEqual(edge["min_capacity"], 2)
                self.assertEqual(edge["max_page_us"], "None")

    def test_independent_physical_model(self):
        jobs = [(2, 1, 3, 1), (2, 1, 4, 5), (1, 1, 0, 4)]
        optimum = m.inf
        for order in permutations(range(3)):
            trial = min(m.ordered_slots(jobs, 3, 2, order, keep) for keep in product((0, 1), repeat=3))
            self.assertEqual(trial, oracle.oracle(jobs, 3, order=order, delta=2))
            optimum = min(optimum, trial)
        self.assertEqual(optimum, oracle.oracle(jobs, 3, delta=2))

    def test_certificate_controls(self):
        turns = [[m.simulator.Turn(2, 2, 4, 4)], [m.simulator.Turn(2, 10, 3, 3)]]
        results = list(m.certificates(turns, 2, 1, "Ours"))
        self.assertEqual(len(results), 6)
        self.assertEqual(results[0]["J_us"], 0)
        self.assertEqual(sum(x["fit_prefetch"] for x in results), 1)
        self.assertEqual({x["batch"] for x in results}, {0, 1, 4, 16})

    def test_estimates_do_not_change_execution_durations(self):
        original = [[m.simulator.Turn(2, 2, 6, 13)]]
        with patch.object(m, "simulate", return_value={}) as stub:
            results = list(m.sensitivity(original, 2, 1, "Ours"))
        self.assertEqual(len(results), 9)
        calls = [c.args[0][0][0] for c in stub.call_args_list]
        self.assertEqual({t.use for t in calls}, {13})
        self.assertEqual({t.estimate for t in calls}, {3, 6, 12})
        self.assertEqual(original[0][0].estimate, 6)

    def test_snapshot_skip_does_not_exclude_other_turns(self):
        path = m.DATA / "fixture"
        seqs = [[m.simulator.Turn(p, 5, 1, 1) for p in [12, 1]] for _ in range(8)]
        meta = dict(capacity=10, delta=1, n=8, data_sha256="sample", pack="test1", panel="P1b")
        with patch.object(m.e, "dataset", return_value=({}, {"test1": seqs})):
            result = m.check((meta, path, "Ours"))
        self.assertEqual([r["turn"] for r in result["skipped"]], [1])
        self.assertEqual([r["turn"] for r in result["labels"]], [2])


if __name__ == "__main__":
    unittest.main()
