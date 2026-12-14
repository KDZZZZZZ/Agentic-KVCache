import json
import unittest
from dataclasses import replace

from unified.core.events import Recorder
from unified.core.plan import Plan
from unified.core.state import RequestState, Snapshot
from unified.backends.simulator import Simulator
from unified.executor.capacity import Candidate, Cut, select_victims
from unified.executor.reclamation import ordered_keys, protocol
from unified.executor.replay import replay
from unified.executor.scheduler import Scheduler
from unified.policies.registry import policy
from unified.protocols.baseline import HERE
from unified.protocols.copilot import requests, wave


class SharedReclaim(unittest.TestCase):
    def setUp(self):
        self.rows = {k: RequestState(k, 4, 100, 1, host=n, touched=t)
                     for k, n, t in (("s2", 4, 1), ("s10", 3, 1), ("target", 0, 4), ("late", 2, 5))}
        keys = tuple(self.rows)
        self.plan = Plan(1, keys, dict.fromkeys(keys, 0), keys[::-1], keys, dict.fromkeys(keys, 0))

    def test_stable_input_ties_and_missing_first(self):
        def order(mode):
            return ordered_keys(self.rows, self.plan, mode, target="target")
        self.assertEqual(order("plan"), ("late", "s10", "s2"))
        self.assertEqual(order("lru"), ("s2", "s10", "late"))
        self.assertEqual(order("miss-lru"), ("s10", "late", "s2"))
        self.rows["s10"] = replace(self.rows["s10"], gpu=4)
        self.assertEqual(order("miss-lru"), ("late", "s2", "s10"))

    def test_preserve_explicit_policy_and_follow_p1_scope(self):
        for name in ("TripleKV", "CacheWise", "snapshot:custom"):
            self.assertEqual(protocol(name, "miss-lru"), protocol(name, "plan"))
        self.assertTrue(protocol("Ours", "lru").respect_order)
        self.assertFalse(protocol("MDD", "lru").respect_order)
        self.assertFalse(protocol("Ours", "plan").respect_order)
        self.assertRaises(ValueError, protocol, "Ours", "unknown")

    def test_explicit_policies_keep_their_complete_event_stream(self):
        group = wave("cal", 32)
        rows = requests(group)

        def trace(name, mode):
            page = group["page_us"]
            b = Simulator(rows, group["host"], group["gpu"], page, page)
            log = Recorder()
            replay(Scheduler(rows, b, policy(name), log, page, group["batch"], protocol(name, mode)))
            for event in log.rows:
                event.pop("planning_ns", None)
            return log.rows

        for name in ("Native", "TripleKV", "CacheWise"):
            with self.subTest(policy=name):
                original = trace(name, "plan")
                self.assertTrue(any(e["kind"] == "evict" for e in original))
                for mode in ("lru", "miss-lru"):
                    self.assertEqual(trace(name, mode), original)

    def test_replay_rejects_protocol_drift_and_predecessor_cut(self):
        from unified.audit.capacity import verify_protocol
        decision = dict(kind="decision", plan=self.plan.encode())
        event = dict(kind="capacity", purpose="demand", reclaim="lru", respect_order=True,
                     target="target", cuts=[["late", 2, 0]])
        actual = protocol("Ours", "lru")
        self.assertEqual(list(verify_protocol([decision, event], actual)), [decision, event])
        for change in (dict(cuts=[["s2", 4, 2]]), dict(reclaim="miss-lru"), dict(respect_order=False)):
            self.assertRaises(ValueError, list, verify_protocol([decision, dict(event, **change)], actual))
        write = dict(event, purpose="write", respect_order=False, cuts=[["s2", 4, 2]])
        self.assertEqual(len(list(verify_protocol([decision, write], actual))), 2)

    def test_missing_first_does_not_change_protected_fallback(self):
        candidates = [Candidate("partial", 3, 0, 3), Candidate("whole", 4, 0, 4)]
        self.assertEqual(select_victims(candidates, 2, True, protected_order=candidates[::-1]),
                         [Cut("whole", 4, 2)])

    def test_predecessor_cannot_be_overridden_on_read_but_write_is_independent(self):
        b = Simulator(list(self.rows.values()), 9, 4, 1)
        b.copies = dict(host={k: r.host for k, r in self.rows.items()}, gpu=dict.fromkeys(self.rows, 0))
        s = Scheduler(list(self.rows.values()), b, None, Recorder(), 1, 4, protocol("Ours", "lru"))
        s.plan = replace(self.plan, retention=dict(s2=4, s10=0, target=0, late=2))
        s.pins.apply(s.plan)
        s.sample()
        self.assertFalse(s.capacity.request("target", 0, 3, "demand"))
        self.assertEqual(b.pins, {"s2": 4, "late": 2})
        self.assertTrue(s.capacity.request("target", 0, 3, "write", commit=False))
        self.assertTrue(s.capacity.request("target", 0, 2, "demand"))
        self.assertEqual(b.pins, {"s2": 4})

    def test_fixed_s70_snapshot_only_changes_legal_victims(self):
        raw = json.loads((HERE / "results/eviction_regression.json").read_text())
        s = Snapshot.decode(raw["snapshots"][0])
        self.assertEqual(s.version, 218)
        plan = policy("Ours").decide(s)
        rows = {r.key: r for r in s.requests}
        floors = dict(s.host_floors)
        for mode in ("plan", "lru", "miss-lru"):
            keys = ordered_keys(rows, plan, mode, target="s64", respect_order=mode != "plan")
            candidates = [Candidate(k, rows[k].host, floors.get(k, 0), plan.retention[k])
                          for k in keys if rows[k].host > floors.get(k, 0)]
            cuts = select_victims(candidates, 4, True)
            self.assertEqual(sum(c.end-c.keep for c in cuts), 4)
            if mode == "plan":
                self.assertEqual(cuts, [Cut("s70", 16, 12)])
            if mode == "miss-lru":
                self.assertNotIn("s70", [c.key for c in cuts])
            self.assertEqual(plan, policy("Ours").decide(s))
