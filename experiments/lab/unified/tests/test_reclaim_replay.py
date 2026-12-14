import unittest
from dataclasses import replace

from unified.audit.reclaim_replay import first_read, replay
from unified.core.plan import Plan
from unified.core.state import RequestState, Snapshot, TierState


class ReclaimReplay(unittest.TestCase):
    def setUp(self):
        rows = (RequestState("s64", 4, 0, 1, turn=1),
                RequestState("s70", 16, 235, 1, host=16, touched=1, turn=1),
                RequestState("s18", 11, 350, 1, host=8, touched=2, turn=1))
        self.s = Snapshot(10, 218, rows, TierState(4, 0, 0, 0), TierState(24, 24, 0, 24),
                          TierState(31, 31, 0, 0), 1, 16, host_floors=())
        order = ("s64", "s18", "s70")
        self.plan = Plan(218, order, dict.fromkeys(order, 0), order[::-1], order, dict.fromkeys(order, 0))

    def test_unprotected_loss_only_changes_victims(self):
        events = [
            dict(kind="decision", at=10, version=218, snapshot=self.s.encode(), plan=self.plan.encode()),
            dict(kind="capacity", version=218, purpose="demand", feasible=True, cuts=[["s70", 16, 12]],
                 protected_gap=0, target="s64"),
            dict(kind="evict", tier="host", version=218, key="s70", before=16, count=4, target="s64"),
            dict(kind="issue", version=218, at=10, key="s64", start=0, count=4, turn=1, demand=True)]
        stats = replay(events)
        self.assertEqual(stats["plan", False]["broken_16"], 1)
        self.assertEqual(stats["lru", False]["broken"], 1)
        for mode in ("miss-plan", "miss-lru"):
            self.assertEqual(stats[mode, False]["broken"], 0)
            self.assertEqual(stats[mode, False]["changed_target"], 0)
        events[2]["count"] = 2
        self.assertRaises(ValueError, replay, events)

    def test_order_protection_and_native_floors(self):
        plan = replace(self.plan, read_order=("s70", "s64", "s18"), prefetch=())
        s = replace(self.s, host_floors=(("s18", 8),))
        self.assertEqual(first_read(s, plan, set(), "lru", False)[0], ("s64", 0, 4))
        self.assertEqual(first_read(s, plan, set(), "lru", True), (None, []))
        self.assertEqual(first_read(replace(s, spare_pages=4), plan, set(), "lru", True),
                         (("s64", 0, 4), []))

    def test_closed_loop_checks_the_declared_rule_past_one_minute(self):
        s = replace(self.s, now=61_000_000, requests=tuple(
            replace(r, due=r.due + 61_000_000) for r in self.s.requests))
        records = [
            dict(kind="decision", version=218, at=s.now, snapshot=s.encode(), plan=self.plan.encode()),
            dict(kind="capacity", version=218, purpose="demand", feasible=True, cuts=[["s18", 8, 4]],
                 protected_gap=0, target="s64"),
            dict(kind="evict", tier="host", version=218, key="s18", before=8, count=4, target="s64"),
            dict(kind="issue", version=218, at=s.now, key="s64", start=0, count=4, turn=1, demand=True)]
        actual = ("miss-lru", True)
        stats = replay(records, observed=actual, window=None)
        self.assertEqual(set(stats), {actual})
        self.assertEqual(stats[actual]["issued"], 1)
        self.assertEqual(stats[actual]["broken"], 0)
        with self.assertRaisesRegex(ValueError, "eviction mismatch"):
            replay(records, observed=("lru", True), window=None)

    def test_prefetch_history_and_protection_are_distinct(self):
        rows = (replace(self.s.requests[0], due=100), *self.s.requests[1:])
        s = replace(self.s, requests=rows)
        plan = replace(self.plan, prefetch=("s64",))
        self.assertEqual(first_read(s, plan, {("s64", 1)}, "lru", False), (None, []))
        self.assertEqual(first_read(s, plan, {("s64", 0)}, "lru", False)[0], ("s64", 0, 4))
        plan = replace(plan, retention=dict(s64=0, s70=16, s18=8))
        self.assertEqual(first_read(s, plan, set(), "lru", False), (None, []))
        self.assertEqual(first_read(self.s, plan, set(), "lru", False)[1], [("s70", 16, 12)])

    def test_miss_first_stops_at_the_cut_and_respects_predecessors(self):
        plan = replace(self.plan, retention=dict(s64=0, s70=16, s18=8), prefetch=())
        # Both are protected. LRU must win, despite s18 being incomplete.
        self.assertEqual(first_read(self.s, plan, set(), "miss-lru", False)[1], [("s70", 16, 12)])
        earlier = replace(plan, read_order=("s70", "s64", "s18"))
        self.assertEqual(first_read(self.s, earlier, set(), "miss-lru", True)[1], [("s18", 8, 4)])

    def test_returned_and_idle_are_not_counted_as_broken_pending_prefixes(self):
        a, b, c = self.s.requests
        s = replace(self.s, requests=(a, replace(b, due=0), c))
        self.assertEqual(first_read(s, self.plan, set(), "plan", False)[1], [("s18", 8, 4)])
        s = replace(self.s, requests=(a, replace(b, phase="idle"), c))
        plan = replace(self.plan, read_order=("s64", "s18"), eviction_priority=("s18", "s64"))
        self.assertEqual(first_read(s, plan, set(), "miss-lru", False)[1], [("s70", 16, 12)])
