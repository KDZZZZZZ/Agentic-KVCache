import unittest
from collections import Counter
from dataclasses import replace

from unified.audit.eviction import compare_reads, first_read, page_set, replay, score
from unified.core.plan import Plan
from unified.core.state import RequestState, Snapshot, TierState
from unified.policies.registry import policy


class EvictionAudit(unittest.TestCase):
    def setUp(self):
        rows = (RequestState("s64", 4, 0, 1, turn=1),
                RequestState("s70", 16, 235, 1, host=16, turn=1),
                RequestState("s18", 11, 350, 1, host=8, turn=1))
        self.s = Snapshot(0, 218, rows, TierState(4, 0, 0, 0), TierState(24, 24, 0, 24),
                          TierState(31, 31, 0, 0), 1, 16, host_floors=())
        order = ("s64", "s18", "s70")
        self.plan = Plan(218, order, dict.fromkeys(order, 0), tuple(reversed(order)), order,
                         dict.fromkeys(order, 0))

    def test_change_only_victim_order(self):
        alt = replace(self.plan, eviction_priority=("s18", "s70", "s64"))
        self.assertEqual(score(self.s, self.plan), score(self.s, alt))
        target, cuts = first_read(self.s, self.plan, set())
        other, swapped = first_read(self.s, alt, set())
        self.assertEqual(target, ("s64", 0, 4))
        self.assertEqual(other, target)
        self.assertEqual(page_set(cuts), {("s70", i) for i in range(12, 16)})
        self.assertEqual(page_set(swapped), {("s18", i) for i in range(4, 8)})

    def test_floors_ready_and_protection(self):
        s = replace(self.s, host_floors=(("s70", 14), ("s18", 6)))
        self.assertEqual(len(page_set(first_read(s, self.plan, set())[1])), 4)
        r = replace(self.s.requests[1], due=0)
        s = replace(s, requests=(s.requests[0], r, s.requests[2]))
        self.assertEqual(first_read(s, self.plan, set()), (None, []))
        keep = dict(s64=0, s70=16, s18=8)
        plan = replace(self.plan, retention=keep)
        self.assertEqual(first_read(self.s, plan, set())[0], ("s64", 0, 4))
        later = replace(self.s.requests[0], due=1)
        self.assertEqual(first_read(replace(self.s, requests=(later, *self.s.requests[1:])), plan, set()),
                         (None, []))

    def test_history_is_scoped_to_turn_and_spares_are_aggregated(self):
        r = replace(self.s.requests[0], due=1)
        s = replace(self.s, requests=(r, *self.s.requests[1:]), spare_pages=3)
        target, cuts = first_read(s, self.plan, {("s64", 0)})
        self.assertEqual(target, ("s64", 0, 4))
        self.assertEqual(page_set(cuts), {("s70", 15)})
        self.assertEqual(first_read(s, self.plan, {("s64", 1)})[0][0], "s18")

    def test_order_only_is_not_a_page_difference(self):
        s = replace(self.s, host_floors=(("s70", 14), ("s18", 6)))
        other = replace(self.plan, eviction_priority=("s18", "s70", "s64"))
        result: Counter[str] = Counter()
        compare_reads(s, (self.plan, other, other), set(), result)
        self.assertEqual((result["ordered_differences"], result["ordered_resolved"]), (1, 1))
        self.assertEqual((result["different_eviction"], result["ours_minus_swap"]), (0, 0))

    def test_swap_difference_includes_snapshots_with_another_mdd_target(self):
        other = replace(self.plan, eviction_priority=("s18", "s70", "s64"))
        mdd = replace(other, read_order=("s18", "s64", "s70"))
        result: Counter[str] = Counter()
        compare_reads(self.s, (self.plan, mdd, other), set(), result)
        self.assertEqual((result["both_read"], result["same_read"]), (1, 0))
        self.assertEqual((result["ours_minus_swap_16"], result["swap_minus_ours_16"]), (4, 0))

    def test_replay_uses_receipts_only_to_verify_the_prediction(self):
        s = self.s
        plan = policy("MDD").decide(s)
        target, cuts = first_read(s, plan, set())
        key, start, count = target
        rows = [dict(kind="decision", at=s.now, version=218, snapshot=s.encode(), plan=plan.encode()),
                dict(kind="capacity", purpose="demand", feasible=True, cuts=cuts, version=218),
                *(dict(kind="evict", tier="host", key=c.key, before=c.end, count=c.end - c.keep, version=218)
                  for c in cuts),
                dict(kind="issue", key=key, start=start, count=count, demand=True, version=218),
                dict(kind="decision", version=219, at=60_000_000)]
        checks = replay(rows, "MDD", True)
        self.assertEqual((checks["mapping_verified"], checks["read_verified"], checks["cuts_verified"]), (1, 1, 1))
        self.assertRaisesRegex(ValueError, "missing eviction", replay, rows[:2] + rows[-2:], "MDD")
        rows[-2]["count"] += 1
        self.assertEqual(replay(rows, "MDD")["read_verified"], 0)
