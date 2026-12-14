"""Regression tests for the single-read experiment, independent of holdout files."""

from collections import Counter
from random import Random
import unittest
from unittest.mock import patch

import rf
import whole


class SingleReadTests(unittest.TestCase):
    def test_16_is_original_on_mixed_snapshots(self):
        rng = Random(882)
        for _ in range(400):
            jobs = []
            for _ in range(rng.randrange(1, 12)):
                n = rng.randrange(1, 90)
                jobs.append(
                    (
                        n,
                        rng.randint(0, n),
                        rng.choice((0, 4, 73, 1000)),
                        rng.randrange(200),
                    )
                )
            cap = max(max(x[0] for x in jobs), sum(x[1] for x in jobs)) + rng.randrange(
                40
            )
            self.assertEqual(rf.decide(jobs, cap, 3), rf.original.decide(jobs, cap, 3))
            b = max(1, max(n - r for n, r, _, _ in jobs))
            self.assertEqual(
                rf.decide(jobs, cap, 3, batch=None), rf.decide(jobs, cap, 3, batch=b)
            )

    def test_only_the_two_original_defaults_change(self):
        rng = Random(391)
        for b in (1, 8, 16, 32, 128, 4096):
            for _ in range(100):
                jobs = []
                for i in range(rng.randint(1, 8)):
                    n = rng.randint(1, max(10, 2 * b))
                    jobs.append((n, rng.randint(0, n), rng.randint(0, 3 * b), i + 1))
                cap = max(
                    max(j[0] for j in jobs), sum(j[1] for j in jobs)
                ) + rng.randrange(2 * b)
                got = rf.decide(jobs, cap, 2, batch=b, counts=Counter())
                with (
                    patch.dict(rf.rank.atomic.__kwdefaults__, batch=b),
                    patch.dict(rf.rank.decide.__kwdefaults__, batch=b),
                ):
                    want = rf.original.decide(jobs, cap, 2)
                self.assertEqual(got, want)

    def test_parameter_controls_gate_and_protected_pages(self):
        jobs = [(80, 40, 0, 1), (30, 25, 0, 1)]
        counts: Counter[str] = Counter()
        rf.decide(jobs, 100, 1, batch=16, counts=counts)
        self.assertEqual(counts["over_B"], 1)
        for b in (40, 50):
            seen: Counter[str] = Counter()
            a = rf.decide(jobs, 100, 1, batch=b, counts=seen)
            self.assertEqual(a.order[0], 1)
            self.assertEqual(sum(a.keep), 100 - 5 - b)
            self.assertEqual(seen["frontier_competing"], 1)

    def test_reserve_fallback_uses_same_parameter(self):
        jobs = [(32, 32, 1, 7), (10, 0, 0, 7)]
        for b in (10, 16, 25):
            records: Counter[str] = Counter()
            actual = rf.decide(jobs, 44, 1, batch=b, counts=records)
            self.assertEqual(records["reserve_only"], 1)
            self.assertEqual(actual, rf.rank.decide(jobs, 44, 1, batch=b))
            self.assertEqual(sum(actual.keep), 44 - 10 - b)

    def test_illegal_parameters(self):
        for b in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                rf.decide([(1, 0, 0, 1)], 100, 1, batch=b)

    def test_no_mid_read_preemption(self):
        sim = rf.e.simulator
        seq = [[sim.Turn(40, 0, 1, 1)], [sim.Turn(3, 6, 1, 1)]]
        raw = sim.simulate(
            seq,
            60,
            1,
            "A",
            batch=0,
            mode="soft",
            profile="paired",
            initial=[0, 0],
            actions=True,
        )
        starts = [
            (x["at"], x["pages"]) for x in raw["events"] if x["event"] == "read_start"
        ]
        self.assertEqual(starts, [(0, 40), (40, 3)])
        self.assertEqual(whole.audit_reads(raw, seq, [0, 0], 60), (2, 0))
        split = sim.simulate(
            seq,
            60,
            1,
            "A",
            batch=16,
            mode="soft",
            profile="paired",
            initial=[0, 0],
            actions=True,
        )
        self.assertGreater(whole.audit_reads(split, seq, [0, 0], 60)[1], 0)

    def test_replay_agrees_with_unmodified_ours(self):
        c, p, _ = next(whole.grid.calibration())
        seq = whole.e.dataset(p, c["data_sha256"])[1]["cal"][: c["n"]]
        actual = whole.measure(seq, c, "Ours")
        reference = whole.e.simulator.simulate(
            seq,
            c["capacity"],
            c["delta"],
            "Ours",
            batch=0,
            mode="soft",
            profile="paired",
        )
        for k in whole.METRICS:
            if k != "plan_cpu_ms":
                self.assertEqual(actual[k], reference[k])
        self.assertEqual(actual["partial_reads"], 0)
