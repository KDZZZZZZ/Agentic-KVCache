"""Exercise acceptance, rollback, reserved slots, and noncanonical retention."""

from collections.abc import Callable
from fractions import Fraction
from typing import Any
from pathlib import Path
from random import Random
import sys
import unittest
from unittest.mock import patch

from pair_reserve import choose as pair, solve, page
from regret_batch import choose as batch
from regret_clock import choose as clock
from regret_read import choose as read
from regret_prefetch import choose as prefetch
from clock_prefix import choose as prefix
from validate_batch import e, planners, q
from observed_returns import observed_simulator

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import check_algorithm_index as index  # noqa: E402


class PressureTests(unittest.TestCase):
    def test_identical_snapshot_opposite_two_turn_outcomes(self):
        jobs = ((10, 4, 8, 1), (5, 3, 0, 29), (2, 1, 25, 23), (23, 9, 0, 12))
        base = solve(jobs, 24, 1)
        proposal = prefix(jobs, 24, 1, preserve_head=True)
        self.assertEqual((base.order, proposal.order), ((0, 1, 2, 3), (1, 0, 2, 3)))
        self.assertEqual(base.keep, proposal.keep)
        self.assertTrue(
            index.check_read_budget("Clock-Slack", jobs, 24, 1, base, proposal)
        )
        for p, starts, value in (
            (base, (8, 8, 25, 49), 57),
            (proposal, (8, 2, 25, 49), 51),
        ):
            self.assertEqual((p.starts, p.cost), (starts, value))
            self.assertEqual(
                page.replay(jobs, 24, p.order, p.keep, 1)[:2], (value, starts)
            )
        methods = planners(("Ours", "Clock-Slack"))
        turn = e.simulator.Turn
        for gap, expected in ((0, [342, 318, 318]), (20, [365, 374, 374])):
            nxt = ((20, 18, 28), (6, gap, 24), (21, 10, 15), (24, 16, 26))
            traces = [
                [turn(n, w, u, u), turn(size, wait, use, use)]
                for (n, _, w, u), (size, wait, use) in zip(jobs, nxt)
            ]
            totals = []
            for mode in ("Ours", "first_only", "Clock-Slack"):
                calls = 0

                def dispatch(_, snapshot, m, d):
                    nonlocal calls
                    calls += 1
                    if calls == 1:
                        self.assertEqual((tuple(snapshot), m, d), (jobs, 24, 1))
                    name = mode
                    if mode == "first_only":
                        name = "Clock-Slack" if calls == 1 else "Ours"
                    return methods[name](tuple(snapshot), m, d)

                with patch.object(e.simulator, "decide", dispatch):
                    result = e.simulator.simulate(
                        traces,
                        24,
                        1,
                        "Ours",
                        initial=[4, 3, 1, 9],
                        batch=16,
                        mode="soft",
                        profile="paired",
                    )
                totals.append(result["J_us"])
            self.assertEqual(totals, expected)

    def test_clock_prefix_interventions(self):
        q.selection.verify_lock()
        cal, d = q.selection.calibration("copilot")
        sim = observed_simulator()
        policies = planners(("Ours", "Clock-Prefix", "Clock-Slack"))
        for seq, scale, reference, actual, reads, lost in (
            (cal[512:544], 0.5, 797711055, 792064624, 10, 32),
            (
                Random(25121509).sample(list(cal), 64)[:32],
                0.55,
                846437677,
                903760186,
                847,
                5,
            ),
        ):
            cap = round(e.cpu.calibrated_capacity(cal, 32) * scale)
            runs = {}
            for name, policy in policies.items():
                changes = []

                def dispatch(_, jobs, m, delta):
                    jobs = tuple(jobs)
                    decision = policy(jobs, m, delta)
                    if name == "Clock-Prefix":
                        before = solve(jobs, m, delta)
                        if before.order != decision.order:
                            after = page.fixed(jobs, m, decision.order, delta)
                            self.assertTrue(
                                index.check_read_budget(
                                    name, jobs, m, delta, before, after
                                )
                            )
                            h = next(i for i in before.order if jobs[i][0] > jobs[i][1])
                            changes.append(after.starts[h] - before.starts[h])
                    return decision

                with patch.object(e.simulator, "decide", dispatch):
                    runs[name] = sim(
                        seq, cap, d, "Ours", batch=16, mode="soft", profile="paired"
                    )
                if name == "Clock-Prefix":
                    self.assertEqual(changes, [lost * d])
            self.assertEqual(runs["Ours"]["J_us"], reference)
            self.assertEqual(runs["Clock-Prefix"]["J_us"], actual)
            self.assertEqual(runs["Clock-Slack"]["J_us"], reference)
            self.assertEqual(
                runs["Clock-Prefix"]["read_pages"] - runs["Ours"]["read_pages"], reads
            )

    def test_same_cut_and_two_reads_fit_before_return(self):
        rng = Random(401295)
        for _ in range(800):
            d = rng.randint(1, 4)
            x = rng.randint(1, 15)
            y = rng.randint(1, x)
            jobs = [
                (x + 3, 3, (x + y) * d + rng.randrange(13), rng.randrange(24)),
                (2, 2, rng.randrange(30), rng.randrange(24)),
                (y + 5, 5, 0, rng.randrange(24)),
            ]
            for _ in range(rng.randrange(1, 7)):
                jobs.append(
                    (rng.randint(1, 10), 0, rng.randrange(40), rng.randrange(80))
                )
            cap = 10 + x + y
            a, b = (
                page._at_k(jobs, cap, first + tuple(range(3, len(jobs))), d, 10, 0, 10)
                for first in ((0, 1, 2), (2, 0, 1))
            )
            self.assertTrue(all(v <= u for u, v in zip(a.starts, b.starts)))
            old, new = (page.replay(jobs, cap, t.order, t.keep, d)[1] for t in (a, b))
            self.assertTrue(all(v <= u for u, v in zip(old, new)))
            self.assertEqual((a.starts[0], old[0]), (b.starts[0], new[0]))

    def test_one_switch_loses_eight_batches(self):
        q.selection.verify_lock()
        cal, d = q.selection.calibration("tracelab_xl")
        methods = planners(("Ours", "Regret-Read", "Regret-Clock"))
        cap = round(e.cpu.calibrated_capacity(cal, 32) * 0.75)
        for method, total, pages, resumes in (
            ("Ours", 221933420, 6708, [20433108, 47639136]),
            ("Regret-Read", 234495720, 6706, [27918504, 49468704]),
            ("second_only", 234495720, 6706, [27918504, 49468704]),
            ("Regret-Clock", 221933420, 6708, [20433108, 47639136]),
        ):
            switches = []
            calls = 0

            def dispatch(policy, jobs, capacity, delta):
                nonlocal calls
                calls += 1
                name = method
                if method == "second_only":
                    name = "Regret-Read" if calls == 2 else "Ours"
                args = tuple(jobs), capacity, delta
                p = methods[name](*args)
                if p.order != methods["Ours"](*args).order:
                    switches.append(calls)
                return p

            with patch.object(e.simulator, "decide", dispatch):
                out = e.simulator.simulate(
                    cal[:32],
                    cap,
                    d,
                    "Ours",
                    batch=16,
                    mode="soft",
                    profile="paired",
                    actions=True,
                    trace_plans=True,
                )
            self.assertEqual((out["J_us"], out["read_pages"]), (total, pages))
            events = out["events"]
            self.assertEqual(
                [
                    a["at"]
                    for a in events
                    if a["event"] == "resume" and a["turn"] == 0 and a["i"] in (0, 2)
                ],
                resumes,
            )
            changed = method in ("Regret-Read", "second_only")
            self.assertEqual(switches, [2] if changed else [])
            if changed:
                times = [a["at"] for a in events if a["event"] == "plan"]
                self.assertEqual(times[:3], [0, 140736, 1266624])
                reads = [
                    a["pages"]
                    for a in events
                    if a["event"] == "read_start"
                    and times[1] <= a["at"] < times[2]
                    and a["i"] == 2
                ]
                self.assertEqual(reads, [16] * 8)
                drops = sum(
                    a["pages"]
                    for a in events
                    if a["event"] == "evict" and a["i"] == 2 and a["at"] <= 8417772
                )
                self.assertEqual(drops, 139 + sum(reads))

    def test_two_slots_and_size_difference(self):
        jobs = ((6, 5, 9, 20), (5, 3, 0, 20), (15, 15, 22, 20), (4, 2, 0, 20))
        self.assertEqual(solve(jobs, 26, 1).order, (3, 1, 0, 2))
        self.assertEqual(pair(jobs, 26, 1).order, (1, 3, 0, 2))
        self.assertEqual(pair(jobs, 27, 1), solve(jobs, 27, 1))

    def test_empty_and_no_physical_miss(self):
        rules: tuple[Callable[..., Any], ...] = (
            pair,
            read,
            batch,
            clock,
            prefetch,
            prefix,
        )
        for jobs in ((), ((4, 4, 0, 1), (3, 3, 1, 1))):
            for rule in rules:
                self.assertEqual(rule(jobs, 9, 1), solve(jobs, 9, 1))

    def test_due_and_prefetch_directions(self):
        jobs: tuple[tuple[int, ...], ...] = (
            (10, 5, 0, 20),
            (17, 12, 0, 20),
            (5, 1, 5, 20),
        )
        base = solve(jobs, 26, 1)
        rules: tuple[Callable[..., Any], ...] = (
            read,
            batch,
            lambda j, m, d: batch(j, m, d, commit=True),
        )
        for rule in rules:
            trial = rule(jobs, 26, 1)
            self.assertEqual(trial.order, (0, 2, 1))
            self.assertEqual(trial.cost, base.cost)
        self.assertEqual(clock(jobs, 26, 1), base)
        jobs = (
            (19, 6, 9, 8),
            (18, 3, 3, 4),
            (20, 15, 0, 13),
            (3, 2, 5, 11),
            (1, 1, 0, 11),
            (8, 4, 0, 1),
        )
        trial = prefetch(jobs, 35, 1)
        self.assertEqual(trial.order, (4, 3, 5, 2, 1, 0))
        self.assertTrue(
            index.check_read_budget(
                "Regret-Prefetch", jobs, 35, 1, solve(jobs, 35, 1), trial
            )
        )
        self.assertEqual(trial.cost, 74)

    def test_clock_improves_both_costs(self):
        jobs = (
            (19, 9, 0, 17),
            (12, 11, 24, 6),
            (5, 2, 3, 5),
            (16, 0, 0, 4),
            (5, 2, 0, 14),
            (12, 0, 0, 9),
        )
        base, trial = solve(jobs, 28, 1), clock(jobs, 28, 1)
        self.assertEqual((base.cost, trial.cost), (124, 123))
        self.assertEqual(prefix(jobs, 28, 1), trial)
        self.assertTrue(
            index.check_read_budget("Regret-Clock", jobs, 28, 1, base, trial)
        )
        self.assertFalse(
            index.check_read_budget("Regret-Clock", jobs, 28, 1, trial, base)
        )

    def test_original_clock_threshold(self):
        rng = Random(351289)
        accepted = rejected = 0
        for _ in range(1000):
            x = rng.randint(1, 30)
            y = rng.randint(1, x)
            d = Fraction(rng.randint(1, 4), 3)
            jobs = [(4, 4, rng.randrange(20), 2), (x + 2, 2, rng.randrange(20), 8)]
            for i in range(rng.randint(1, 5)):
                jobs.append((3, 3, rng.randrange(36), i))
            g = len(jobs)
            jobs.append((y + 1, 1, 0, 5))
            m = sum(j[0] for j in jobs)
            old = page.fixed(jobs, m, range(g + 1), d)
            new = page.fixed(jobs, m, (0, g, *range(1, g)), d)
            unchanged = old.starts[2:g] == new.starts[2:g]
            self.assertEqual(unchanged, old.starts[2] >= (x + y) * d)
            if unchanged:
                accepted += 1
                self.assertLessEqual(new.cost, old.cost)
            else:
                rejected += 1
                self.assertGreater(new.starts[2], old.starts[2])
            initial, moved = (
                page.replay(jobs, m, p.order, p.keep, d)[0] for p in (old, new)
            )
            self.assertLessEqual(moved, initial)
        self.assertGreater(min(accepted, rejected), 100)

    def test_independent_vector_check(self):
        jobs = ((6, 2, 0, 1), (4, 3, 9, 3), (7, 3, 0, 8))
        base = solve(jobs, 9, 1)
        for k, expected in (
            ((2, 0, 3), True),
            ((1, 1, 3), False),
            ((2, 1, 3), False),
            ((2, 3), False),
        ):
            self.assertEqual(
                index.check_retention("Release-Vector", jobs, 9, 1, base, k), expected
            )

    def test_random_guards(self):
        rng = Random(86309)
        rules: dict[str, Callable[..., Any]] = {
            "Regret-Read": read,
            "Regret-Batch": batch,
            "Regret-Clock": clock,
            "Regret-Prefetch": prefetch,
            "Clock-Prefix": prefix,
        }
        for case in range(320):
            d: Fraction | int = Fraction(3, 2) if case % 2 else 1
            jobs = []
            for _ in range(rng.randint(2, 8)):
                n = rng.randint(1, 36)
                jobs.append(
                    (
                        n,
                        rng.randrange(n + 1),
                        rng.choice([0, rng.randint(1, 60)]) * d,
                        rng.randrange(30),
                    )
                )
            m = max(
                max(j[0] for j in jobs), sum(j[1] for j in jobs) + rng.randrange(16)
            )
            p = solve(jobs, m, d)
            t = pair(jobs, m, d)
            self.assertTrue(t.K >= p.K and t.cost <= p.cost)
            for name, rule in rules.items():
                t = rule(jobs, m, d)
                self.assertTrue(index.check_read_budget(name, jobs, m, d, p, t))
                self.assertEqual(page.fixed(jobs, m, t.order, d), t)


if __name__ == "__main__":
    unittest.main()
