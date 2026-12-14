"""Two cold reads with free continuation, then a real paired soft replay."""

from functools import cache
import unittest
from unittest.mock import patch

from batch_cut import Decision, solve
from live_cut_probe import e
import regret_batch
import regret_read


def optimal_waits(
    h: int, g: int, batch: int, delta: int, w: int
) -> tuple[int, int, int]:
    """Charge waiting over each read interval. Both prefixes fit concurrently.

    A known return w gates use, never reading. Idling cannot help, so after
    the forced block we can enumerate every page interleaving without gaps.
    """

    @cache
    def remaining(i: int, j: int) -> int:
        if (i, j) == (h, g):
            return 0
        t = (i + j) * delta
        wait = delta if j < g else 0
        choices = []
        if i < h:
            wait += max(0, t + delta - max(t, w))
            choices.append(remaining(i + 1, j))
        if j < g:
            choices.append(remaining(i, j + 1))
        return wait + min(choices)

    def forced(i: int, j: int) -> int:
        # Neither read completes before the end of the first block.
        t = (i + j) * delta
        return t + max(0, t - w) + remaining(i, j)

    return remaining(0, 0), forced(min(batch, h), 0), forced(0, min(batch, g))


class FirstBatchRegretTests(unittest.TestCase):
    def test_optimal_continuations_and_worst_regrets(self) -> None:
        cases = [(h, g) for h in range(1, 8) for g in range(1, 9)]
        for h, g in cases + [(20, 35), (20, 36), (20, 37)]:
            for batch in (1, 2, 4, 16) if h < 20 else (16,):
                for delta in (1, 3):
                    x, y = h * delta, g * delta
                    p, q = min(batch * delta, x), min(batch * delta, y)
                    worst_h = worst_g = 0
                    # All schedules finish by x+y. Later returns add no waiting.
                    for w in range(x + y + 2):
                        opt, first_h, first_g = optimal_waits(h, g, batch, delta, w)
                        hg = max(0, x - w) + x + y
                        gh = y + max(0, x + y - w)
                        self.assertEqual(
                            (opt, first_h, first_g),
                            (
                                min(hg, gh),
                                min(hg, gh + p),
                                min(gh, hg + max(w, x + q) - max(w, x)),
                            ),
                            (h, g, batch, delta, w),
                        )
                        worst_h = max(worst_h, first_h - opt)
                        worst_g = max(worst_g, first_g - opt)
                    self.assertEqual((worst_h, worst_g), (p, min(q, max(0, y - x))))
                    self.assertEqual(worst_g < worst_h, y < x + p)

    def test_return_interrupts_the_37_page_read(self) -> None:
        jobs = ((20, 0, 1, 1), (37, 0, 0, 1))
        traces = [[e.simulator.Turn(n, w, u, u)] for n, _, w, u in jobs]
        base = solve(jobs, 57, 1)
        self.assertEqual((base.order, base.cost), ((0, 1), 76))
        self.assertEqual(regret_read.choose(jobs, 57, 1).order, (1, 0))
        self.assertEqual(regret_batch.choose(jobs, 57, 1), base)
        for planner, first, expected in (
            (solve, 0, 76),
            (regret_read.choose, 1, 92),
            (regret_batch.choose, 0, 76),
        ):

            def decide(policy, pending, capacity, delta):
                plan = planner(tuple(pending), capacity, delta)
                return Decision(plan.order, plan.keep, (0,) * len(pending))

            with patch.object(e.simulator, "decide", decide):
                result = e.simulator.simulate(
                    traces,
                    57,
                    1,
                    "Ours",
                    initial=[0, 0],
                    batch=16,
                    mode="soft",
                    profile="paired",
                    actions=True,
                )
            self.assertEqual(result["J_us"], expected)
            self.assertEqual(result["evicted_pages"], 0)
            log = result["events"]
            reads = [
                (a["at"], a["i"], a["pages"]) for a in log if a["event"] == "read_start"
            ]
            self.assertEqual(reads[:2], [(0, first, 16), (16, 0, 16 if first else 4)])
            self.assertEqual([a["at"] for a in log if a["event"] == "refresh"], [16])


if __name__ == "__main__":
    unittest.main()
