from dataclasses import replace
import json
import unittest

from unified.audit.eviction import first_read
from unified.core.state import RequestState, Snapshot, TierState
from unified.audit.archived_eviction import policy
from unified.policies.lab import project
from unified.protocols.baseline import HERE, engine
from unified.run import matrix


class EvictionPolicy(unittest.TestCase):
    def setUp(self):
        rows = (RequestState("long", 16, 100, 20), RequestState("short", 4, 499, 20),
                RequestState("hot", 16, 505, 20, host=16), RequestState("partial", 11, 520, 20, host=8))
        self.s = Snapshot(500, 2, rows, TierState(4, 0, 0, 0), TierState(24, 24, 0, 24),
                          TierState(47, 47, 0, 0), 10, 16, host_floors=())

    def test_recorded_long_prefix_and_speculative_bypass(self):
        data = json.loads((HERE / "results/eviction_regression.json").read_text())
        states = {s.version: s for s in map(Snapshot.decode, data["snapshots"])}
        s = states[218]
        hints = {(r.key, r.turn) for r in s.pending if r.key in s.prefetched}
        base = policy("Ours").decide(s)
        self.assertEqual(first_read(s, base, hints), (("s64", 0, 4), [("s70", 16, 12)]))
        for name in ("Ours-MDD-Evict", "Ours-Loss-Evict", "Ours-MDD-Guard"):
            plan = policy(name).decide(s)
            self.assertEqual(plan.retention, base.retention)
            self.assertEqual(first_read(s, plan, hints), (("s64", 0, 4), [("s18", 8, 4)]))

        s = states[220]  # Separate historical snapshot, not a simulated continuation.
        hints = {(r.key, r.turn) for r in s.pending if r.key in s.prefetched}
        parent = policy("Ours-MDD-Evict").decide(s)
        child = policy("Ours-MDD-Guard").decide(s)
        self.assertEqual(parent, replace(child, read_order=parent.read_order))
        self.assertEqual(first_read(s, parent, hints)[0], ("s72", 0, 4))
        read, cuts = first_read(s, child, hints)
        self.assertEqual(read, ("s11", 0, 16))
        self.assertTrue(all(c.keep >= child.retention.get(c.key, 0) for c in cuts))

    def test_only_eviction_changes(self):
        for now in (0, 490, 500, 2500):
            s = replace(self.s, now=now)
            ours, mdd = (policy(name).decide(s) for name in ("Ours", "MDD"))
            new = policy("Ours-MDD-Evict").decide(s)
            new.validate(s)
            self.assertEqual(new, replace(ours, eviction_priority=mdd.eviction_priority))
            loss = policy("Ours-Loss-Evict").decide(s)
            loss.validate(s)
            self.assertEqual(replace(loss, eviction_priority=ours.eviction_priority), ours)

    def test_loss_charges_queue_entry_only_to_full_prefix(self):
        from unified.audit.archived_eviction import loss_order
        order = tuple(r.key for r in self.s.pending)
        victims = loss_order(self.s, order)
        self.assertLess(victims.index("partial"), victims.index("hot"))

    def test_screen_rotates_only_requested_variants(self):
        methods = ["Ours-MDD-Evict", "Ours", "Ours-Loss-Evict", "Ours-MDD-Age", "MDD"]
        trials = list(matrix("sglang", [256], ["cal"], methods, 3, 0, tiers=["tight"]))
        self.assertEqual(len(trials), 15)
        self.assertEqual([t["policy"] for t in trials[:5]], methods)
        self.assertTrue(all({t["policy"] for t in trials if t["repeat"] == i} == set(methods) for i in range(3)))
        formal = ["Ours", "MDD", "Native", "CacheWise", "TripleKV"]
        trials = list(matrix("sglang", [64], ["test1"], formal, 3, 0, tiers=["tight"]))
        self.assertEqual(len(trials), 15)
        self.assertEqual([t["policy"] for t in trials[:2]], [formal[0], "Native"])

    def test_aged_demand_promotes_oldest_and_resolves_its_exact_cut(self):
        plan = policy("Ours-MDD-Age").decide(self.s)
        self.assertEqual(plan.read_order[0], "long")
        plan.validate(self.s)
        rows, jobs, cap = project(self.s)
        order = [next(i for i, r in enumerate(rows) if r.key == k) for k in plan.read_order]
        fixed = engine.page.fixed(jobs, cap, order, self.s.page_us)
        self.assertEqual(tuple(plan.retention[r.key] for r in rows), tuple(fixed.keep))
        self.assertEqual(plan.eviction_priority, policy("MDD").decide(self.s).eviction_priority)
        early = replace(self.s, now=200)
        self.assertEqual(policy("Ours-MDD-Age").decide(early), policy("Ours-MDD-Evict").decide(early))

    def test_only_a_feasible_prefetch_can_yield_to_an_old_demand(self):
        from unified.audit.archived_eviction import guard_prefetch
        from unified.core.plan import Plan
        rows = (RequestState("early", 4, 510, 20), RequestState("young", 4, 495, 20),
                RequestState("old", 16, 1, 20), RequestState("hot", 16, 515, 20, host=16))
        s = replace(self.s, requests=rows, host=TierState(32, 16, 0, 16))
        keys = tuple(r.key for r in rows)
        keep = dict.fromkeys(keys, 0)
        keep["hot"] = 16
        p = Plan(s.version, keys, keep, keys[::-1], keys, dict.fromkeys(keys, 0))
        adjusted = guard_prefetch(s, p)
        self.assertEqual(adjusted, replace(p, read_order=("old", "early", "young", "hot")))
        for unavailable in (
            replace(s, prefetched=("early",)),
            replace(s, host=TierState(30, 16, 0, 16)),  # old needs 16 unprotected pages
            replace(s, requests=(replace(rows[0], due=490), *rows[1:])),
            replace(s, requests=(*rows[:2], replace(rows[2], due=499), rows[3])),
        ):
            self.assertEqual(guard_prefetch(unavailable, p), p)
        self.assertEqual(Snapshot.decode(replace(s, prefetched=("early",)).encode()).prefetched, ("early",))
        for prefix in ("Ours-Loss", "Ours-MDD"):
            self.assertEqual(policy(prefix + "-Guard").decide(replace(s, now=0)),
                             policy(prefix + "-Evict").decide(replace(s, now=0)))
            guarded = policy(prefix + "-Guard").decide(s)
            plain = policy(prefix + "-Evict").decide(s)
            self.assertEqual(replace(guarded, read_order=plain.read_order), plain)
