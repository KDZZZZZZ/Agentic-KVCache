"""Small regression cases for incumbent selection and tool-return scheduling."""
from fractions import Fraction
from itertools import permutations
from math import inf
import random
import unittest
from unittest.mock import patch

from run import simulate, Turn, warm
from refresh_eval import HERE, original, run_arm, cpu
from scheduling_variants import page, solve_with_prefixes
import prefix_solver


JOBS = [(1, 0, 1, 3), (1, 0, 2, 1), (1, 0, 5, 1)]


class RefreshTests(unittest.TestCase):
    def test_driver_does_not_advance_between_candidates(self):
        class Clock:
            now = 0
            finish = inf

            def setup(self, hot):
                pass

            def trim(self, i, length):
                pass

            def start(self, i, offset, count):
                self.finish = self.now + count

            def advance(self, deadline):
                # Even a zero-duration sleep advances a real monotonic clock.
                self.now = max(self.now + 1, min(deadline, self.finish))
                return self.now

            def ready(self):
                return self.now >= self.finish

            def complete(self):
                self.finish = inf

        traces = [[Turn(3, 0, 1, 10)], [Turn(3, 0, 1, 1)], [Turn(1, 4, 1, 1)]]
        args = dict(batch=16, mode="soft", initial=[3, 0, 0], profile="paired", actions=True)
        expected = simulate(traces, 4, 1, "Ours", **args)
        actual = simulate(traces, 4, 1, "Ours", driver=Clock(), **args)
        self.assertEqual(next((e["at"], e["i"]) for e in actual["events"]
                              if e["event"] == "read_start"), (0, 2))
        self.assertEqual(actual["events"], expected["events"])

    def test_positive_incumbent(self):
        costs = [page.fixed(JOBS, 1, order).cost for order in permutations(range(3))]
        self.assertEqual(costs, [5, 5, 6, 6, 15, 13])
        self.assertEqual(prefix_solver.exact_order(JOBS, 1), (1, 0, 2))
        self.assertEqual(solve_with_prefixes(JOBS, 1), page.fixed(JOBS, 1, (0, 1, 2)))
        traces = [[Turn(n, w, u, u)] for n, _, w, u in JOBS]
        out = simulate(traces, 1, 1, "Ours", batch=16, mode="soft", initial=[0]*3, profile="paired")
        self.assertEqual((out["J_us"], out["read_pages"]), (5, 3))

    def test_legacy_order_and_executed_cost_are_distinct(self):
        traces = [[Turn(n, w, u, u)] for n, _, w, u in JOBS]
        args = dict(batch=16, mode="soft", initial=[0]*3, profile="paired", actions=True,
                    refresh_on_return=False)
        self.assertEqual(original.solve_with_prefixes(JOBS, 1).cost, 6)
        with patch("scheduling_variants.solve_with_prefixes", original.solve_with_prefixes):
            old = simulate(traces, 1, 1, "Ours", respect_order=False, **args)
            ordered = simulate(traces, 1, 1, "Ours", respect_order=True, **args)
        self.assertEqual((old["J_us"], old["read_pages"]), (8, 4))
        self.assertEqual((ordered["J_us"], ordered["read_pages"]), (6, 3))
        self.assertEqual([(e["at"], e["i"]) for e in old["events"] if e["event"] == "evict"], [(1, 1)])
        self.assertFalse(any(e["event"] == "evict" for e in ordered["events"]))

    def test_returns_coalesce_after_io(self):
        traces = [[Turn(4, 0, 1, 1)], [Turn(5, 1, 1, 1)], [Turn(5, 2, 1, 1)]]
        seen = []
        out = simulate(traces, 14, 3, "Ours", batch=4, mode="soft", profile="paired",
                       actions=True, initial=[0, 0, 0], trace_plans=True, respect_order=True,
                       refresh_on_return=lambda now, ids: seen.append((now, ids)) or True)
        self.assertEqual(seen, [(12, (1, 2))])
        self.assertEqual(out["return_replans"], 1)
        at = [e["event"] for e in out["events"] if e["at"] == 12]
        self.assertLess(at.index("read_complete"), at.index("refresh"))
        self.assertLess(at.index("refresh"), at.index("plan"))
        self.assertLess(at.index("plan"), at.index("read_start"))

    def test_capacity_can_skip_a_blocked_job(self):
        traces = [[Turn(3, 0, 1, 10)], [Turn(3, 0, 1, 1)], [Turn(1, 4, 1, 1)]]
        opts = dict(batch=16, mode="soft", initial=[3, 0, 0], profile="paired", actions=True)
        result = simulate(traces, 4, 1, "Ours", trace_plans=True, **opts)
        other = simulate(traces, 4, 1, "A", **opts)
        self.assertEqual(result.keys(), other.keys())
        self.assertEqual(other["return_replans"], 0)
        events = result["events"]
        self.assertEqual(next(e["order"] for e in events if e["event"] == "plan"), [0, 1, 2])
        self.assertEqual([e["i"] for e in events if e["event"] == "resume"], [0, 2, 1])
        with self.assertRaises(ValueError):
            simulate(traces, 4, 1, "A", respect_order=True, **opts)

    def test_short_prefetch_is_a_separate_diagnostic(self):
        traces = [[Turn(3, 5, 1, 1)], [Turn(3, 0, 3, 3)]]
        opts = dict(batch=16, mode="soft", initial=[0, 3], profile="paired", actions=True)
        full = simulate(traces, 4, 1, "Ours", **opts)
        short = simulate(traces, 4, 1, "Ours", fit_prefetch=True, **opts)
        self.assertEqual((full["J_us"], short["J_us"]), (1, 0))
        self.assertEqual([(e["at"], e["pages"]) for e in short["events"]
                          if e["event"] == "read_start"], [(0, 1), (3, 2)])

    def test_random_capacity_and_progress(self):
        rng = random.Random(7702)
        for _ in range(300):
            cap = rng.randint(1, 12)
            seq = [[Turn(rng.randint(1, cap), rng.randrange(12), rng.randrange(7), rng.randrange(8))
                    for _ in range(rng.randint(1, 4))] for _ in range(rng.randint(1, 7))]
            out = simulate(seq, cap, rng.randint(1, 5), "Ours", batch=rng.choice((1, 4, 16)),
                           mode="soft", profile="paired")
            self.assertEqual(out["recoveries"], sum(map(len, seq)))
            self.assertLessEqual(out["peak_pages"], cap)
            self.assertLessEqual(out["return_replans"], out["recoveries"])

    def test_freeinference_single_intervention_and_general_rule(self):
        _, packs = cpu.load_dataset(HERE.parent / "data/freeinference.json.gz")
        traces = packs["test2"][:16]
        meta = dict(capacity_pages=29806, page_us=500)
        once, _ = run_arm(traces, meta, (0, 0, 0), callback=lambda t, ids: t == 64_413_500)
        general, _ = run_arm(traces, meta, (0, 1, 0))
        self.assertEqual((once["J_us"], once["max_us"], once["read_pages"], once["return_replans"]),
                         (17_812_000, 6_264_000, 43_209, 1))
        self.assertEqual((general["J_us"], general["max_us"], general["read_pages"]),
                         (17_817_000, 6_264_000, 43_499))
        default = simulate(traces, 29806, 500, "Ours", batch=16, profile="paired", mode="soft")
        self.assertEqual((default["J_us"], default["max_us"], default["read_pages"]),
                         (17_612_500, 14_676_500, 25_507))

    def test_skip_zero_and_keep_free_tie(self):
        with patch.object(prefix_solver, "exact_order", side_effect=AssertionError):
            self.assertEqual(solve_with_prefixes([], 1).cost, 0)
            self.assertEqual(solve_with_prefixes([(1, 0, 1, 1)], 1).cost, 0)
        jobs = [(1, 0, 1, 1), (1, 1, 2, 1)]
        self.assertEqual(solve_with_prefixes(jobs, 1, 2), page.fixed(jobs, 1, (1, 0), 2))

    def test_guard_selects_whole_plan(self):
        rng = random.Random(701)
        for _ in range(500):
            cap = rng.randint(1, 9)
            sizes = [rng.randint(1, cap) for _ in range(rng.randint(1, 8))]
            jobs = [(n, h, rng.randrange(12), rng.randrange(8))
                    for n, h in zip(sizes, warm(sizes, cap))]
            delta = Fraction(rng.randint(1, 6), rng.randint(1, 4))
            base = page.fixed(jobs, cap, sorted(range(len(jobs)), key=lambda i: jobs[i][2]), delta)
            free = page.fixed(jobs, cap, prefix_solver.exact_order(jobs, cap, delta), delta)
            chosen = solve_with_prefixes(iter(jobs), cap, delta)
            self.assertEqual(chosen, base if not base.cost or base.cost < free.cost else free)


if __name__ == "__main__":
    unittest.main()
