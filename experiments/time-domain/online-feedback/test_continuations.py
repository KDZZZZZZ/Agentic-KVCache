"""Two turns suffice to reverse the exact first-snapshot ranking."""

import unittest
from unittest.mock import patch

from action_gap import e
from policies import Decision


def intervene(first, second, order):
    """Only the initial order differs. Allow the same online replanner thereafter."""
    traces = [
        [e.simulator.Turn(1, gap, use, use) for gap, use in pair]
        for pair in zip(first, second, strict=True)
    ]
    initial: list[tuple[tuple, int]] = []

    def choose(policy, jobs, capacity, delta):
        if initial:
            return e.methods.decide(policy, jobs, capacity, delta)
        plan = e.page.fixed(jobs, capacity, order, delta)
        initial.append((tuple(jobs), plan.cost))
        return Decision(order, plan.keep, (0, 0))

    with patch.object(e.simulator, "decide", choose):
        outcome = e.simulator.simulate(
            traces,
            1,
            1,
            "Ours",
            initial=[0, 0],
            batch=16,
            mode="soft",
            profile="paired",
            actions=True,
        )
    jobs, cost = initial[0]
    return jobs, cost, outcome["J_us"], outcome["read_pages"]


class Continuations(unittest.TestCase):
    def test_positive_gaps(self):
        first, second = ((1, 1), (1, 2)), ((1, 1), (5, 1))
        self.assertEqual(intervene(first, second, (0, 1))[1:], (2, 4, 2))
        self.assertEqual(intervene(first, second, (1, 0))[1:], (3, 3, 3))

    def test_identical_inputs_opposite_winners(self):
        first = ((0, 1), (0, 2))
        for h in (2, 3, 5, 100):
            for second, totals in (
                (((0, h), (h + 3, 1)), (h + 4, 5)),
                (((h + 4, 1), (0, h)), (4, h + 5)),
            ):
                for order, cost, total in zip(
                    ((0, 1), (1, 0)), (4, 5), totals, strict=True
                ):
                    jobs, f, j, _ = intervene(first, second, order)
                    self.assertEqual(jobs, ((1, 0, 0, 1), (1, 0, 0, 2)))
                    self.assertEqual((f, j), (cost, total))


if __name__ == "__main__":
    unittest.main()
