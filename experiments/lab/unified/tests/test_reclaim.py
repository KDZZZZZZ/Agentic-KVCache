import unittest
from types import SimpleNamespace
from itertools import product
from unittest.mock import patch

from unified.backends.simulator import Simulator
from unified.core.events import Recorder
from unified.core.plan import Plan
from unified.core.state import RequestState
from unified.executor.capacity import Candidate, Cut, select_victims
from unified.executor.scheduler import Scheduler


class Selection(unittest.TestCase):
    def test_unprotected_suffix_first_and_only_minimal_unlock(self):
        rows = [Candidate("a", 8, 2, 7), Candidate("b", 5, 1, 0)]
        self.assertEqual(select_victims(rows, 4, True), [Cut("a", 8, 7), Cut("b", 5, 2)])
        self.assertEqual(select_victims(rows, 7, True), [Cut("a", 8, 5), Cut("b", 5, 1)])
        self.assertIsNone(select_victims(rows, 7, False))
        self.assertIsNone(select_victims(rows, 11, True))
        self.assertEqual(select_victims(rows, 0, True), [])

    def test_all_two_key_resource_bounds(self):
        for fa, fb, ha, hb in product(range(4), repeat=4):
            rows = [Candidate("a", 3, fa, ha), Candidate("b", 3, fb, hb)]
            bare = sum(r.end - max(r.floor, r.protected) for r in rows)
            for gap, force in product(range(8), (True, False)):
                cuts = select_victims(rows, gap, force)
                self.assertEqual(cuts is not None, gap <= (6 - fa - fb if force else bare))
                if cuts is None:
                    continue
                self.assertEqual(sum(c.end - c.keep for c in cuts), gap)
                self.assertEqual(len(set(c.key for c in cuts)), len(cuts))
                kept = {c.key: c.keep for c in cuts}
                self.assertTrue(all(kept.get(r.key, 3) >= r.floor for r in rows))
                self.assertEqual(sum(max(0, r.protected - kept.get(r.key, 3)) for r in rows),
                                 max(0, gap - bare))


class Allocation(unittest.TestCase):
    def setUp(self):
        rows = [RequestState(k, 4, 0 if k in "ar" else 100, 2) for k in "arbc"]
        self.backend = Simulator(rows, 12, 4, 2)
        self.backend.copies["gpu"] = dict.fromkeys("arbc", 0)
        self.state = s = Scheduler(rows, self.backend, None, Recorder(), 2, 4)
        s.arrivals()
        s.version = 1
        s.plan = Plan(1, tuple("arbc"), dict(a=0, r=4, b=4, c=2), tuple("rbca"), (), {})
        s.pins.apply(s.plan)
        s.sample()
        self.log = s.recorder.rows

    def test_demand_trims_only_shortfall_and_preserves_ready(self):
        s = self.state
        self.assertTrue(s.capacity.request("a", 0, 4, "demand"))
        self.assertEqual(self.backend.pins, dict(r=4, b=2, c=2))
        self.assertEqual(self.backend.copies["host"], dict(a=0, r=4, b=2, c=2))
        self.assertEqual([e["key"] for e in self.log if e["kind"] == "trim"], ["b"])
        self.assertEqual(self.log[-1]["reclaimed"], 4)
        self.assertIn("demand_pressure", s.dirty)

    def test_writes_preview_without_unpin_and_commit_rechecks(self):
        s = self.state
        self.assertTrue(s.capacity.request("a", 0, 3, "write", commit=False))
        self.assertEqual(self.backend.pins, dict(r=4, b=4, c=2))
        self.assertFalse(s.capacity.request("a", 0, 9, "write"))
        self.assertEqual(self.backend.pins, dict(r=4, b=4, c=2))
        self.assertTrue(s.capacity.request("a", 0, 3, "write"))
        self.assertEqual(self.backend.pins, dict(r=4, b=3, c=2))
        self.assertEqual([e["gap"] for e in self.log if e["kind"] == "capacity"], [3, 9, 3])

    def test_prefetch_cannot_displace_protection(self):
        s = self.state
        self.assertFalse(s.capacity.request("a", 0, 4, "prefetch"))
        self.assertEqual(self.backend.copies["host"]["c"], 4)
        self.assertTrue(s.capacity.request("a", 0, 2, "prefetch"))
        self.assertEqual(self.backend.pins, dict(r=4, b=4, c=2))

    def test_unchanged_renewal_does_not_drop_a_lock(self):
        from dataclasses import replace
        with patch.object(self.backend, "unpin", side_effect=AssertionError):
            self.state.pins.apply(replace(self.state.plan, snapshot_version=2))
        self.assertEqual([e["reason"] for e in self.log[-3:]], ["renewed"] * 3)

    def test_incorrect_release_receipt_stops_before_issue(self):
        with patch.object(self.backend, "evict", return_value=0):
            self.assertRaisesRegex(RuntimeError, "reclaim", self.state.capacity.request, "a", 0, 4, "demand")
        self.assertFalse(any(e["kind"] == "issue" for e in self.log))

    def test_deferred_prefetch_retries_only_after_a_material_change(self):
        rows = [RequestState(k, 4, 10 if k == "a" else 100, 1) for k in "abc"]
        b = Simulator(rows, 8, 4, 1)
        rule = SimpleNamespace(decide=lambda s: Plan(s.version, tuple("abc"), dict(a=0, b=4, c=4),
                                                      tuple("abc"), ("a",), dict.fromkeys("abc", 0)))
        s = Scheduler(rows, b, rule, Recorder(), 1, 4)
        for t in range(4):
            s.tick(t)
        self.assertEqual(sum(e["kind"] == "capacity" for e in s.recorder.rows), 1)
        # Same aggregate L2 counters, different legal prefixes.
        with patch.object(b, "host_layout", return_value=({"b": 2}, {})):
            s.tick(4)
            self.assertEqual(s.version, 2)
        s.tick(10)
        self.assertEqual(s.version, 3)
        self.assertTrue(s.queue.ticket.demand)
