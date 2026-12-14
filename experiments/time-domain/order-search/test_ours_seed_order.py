"""Ours seed parity, strict improvement and both registered Dynasearch modes."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import ours_seed_order as planner
from prefix_solver import page, solve_with_prefixes


class OursSeedTests(unittest.TestCase):
    def test_positive_tie_and_return_guard(self):
        tie = ((1, 0, 19, 7), (1, 1, 1, 4), (1, 0, 20, 4), (2, 1, 14, 5), (2, 0, 6, 2))
        self.assertEqual(planner.ours_seed(tie, 2, 2).order, (1, 4, 3, 2, 0))
        guard = (
            (3, 1, 47, 23),
            (6, 5, 27, 44),
            (4, 0, 25, 32),
            (4, 1, 3, 22),
            (2, 1, 5, 13),
        )
        self.assertEqual(planner.ours_seed(guard, 11, 2).order, (3, 4, 2, 1, 0))

    def test_zero_skips_search(self):
        jobs = ((1, 0, 10, 3), (2, 2, 0, 2))
        with (
            patch.object(planner.high_order, "order") as construct,
            patch.object(planner.search, "_search") as search,
        ):
            for exact in (False, True):
                self.assertEqual(planner.solve(jobs, 3, 1, exact=exact).cost, 0)
            construct.assert_not_called()
            search.assert_not_called()

    def test_equal_and_worse_orders_are_rejected(self):
        jobs = ((2, 0, 0, 0), (2, 0, 0, 0), (3, 0, 0, 0))
        seed = solve_with_prefixes(jobs, 7, 1)
        for other in [(1, 0, 2), (2, 1, 0)]:
            proposal = page.fixed(jobs, 7, other, 1)
            self.assertNotEqual(seed.order, proposal.order)
            self.assertGreaterEqual(proposal.cost, seed.cost)
            for exact in (False, True):
                with patch.object(
                    planner.search,
                    "_search",
                    return_value=SimpleNamespace(plan=proposal),
                ) as search:
                    self.assertEqual(planner.solve(jobs, 7, 1, exact=exact), seed)
                    self.assertEqual(search.call_count, 1)
                    self.assertEqual(search.call_args.args[-3:], (seed.order, 3, exact))

    def test_native_limits_fall_back_to_original_seed(self):
        jobs = ((2, 0, 0, 2), (3, 0, 0, 1))
        delta = 1_000_001
        self.assertEqual(
            planner.ours_seed(jobs, 3, delta), solve_with_prefixes(jobs, 3, delta)
        )

    def test_fresh900_matches_ours_and_preserves_ordered_cost(self):
        data = Path(__file__).resolve().parents[1] / "refinement/results/fresh.csv"
        totals = {False: [0, 0, 0], True: [0, 0, 0]}
        with data.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 900)
        for row in rows:
            jobs = tuple(map(tuple, json.loads(row["jobs"])))
            cap, delta, opt = (int(row[key]) for key in ("capacity", "delta", "OPT"))
            reference = solve_with_prefixes(jobs, cap, delta)
            self.assertEqual(planner.ours_seed(jobs, cap, delta), reference)
            for exact in totals:
                plan = planner.solve(jobs, cap, delta, exact=exact)
                self.assertEqual(plan, page.fixed(jobs, cap, plan.order, delta))
                self.assertLessEqual(plan.cost, reference.cost)
                self.assertGreaterEqual(plan.cost, opt)
                if plan.cost == reference.cost:
                    self.assertEqual(plan, reference)
                totals[exact][0] += plan.cost == opt
                totals[exact][1] += plan.cost
                totals[exact][2] += plan.cost < reference.cost
        self.assertEqual(totals, {False: [854, 148397, 169], True: [853, 148398, 169]})


if __name__ == "__main__":
    unittest.main()
