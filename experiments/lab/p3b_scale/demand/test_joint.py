"""Exercise the demand lifetime in isolation and on a verified WSL copy."""
import importlib.util
from queue import Queue
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

from p3b_scale.demand import install, joint, resident
from p3b_scale.demand.test_owner import OwnerEngine


def engine(policy="Ours"):
    e = OwnerEngine(policy)
    e.cache._p3b_demand.registered = {"engine-" + sid: v for sid, v in e.registered.items()}
    return e


class LifetimeTest(unittest.TestCase):
    def test_supersede_future_carry_due_and_queued_until_admission(self):
        e = engine()
        req = NS(cache_salt="engine-hot", rid="ready")
        allocation = {"engine-hot": (128, 200, 0), "engine-cold": (64, 110, 1), "engine-other": (64, 160, 2)}
        self.assertEqual(joint.commit_targets(e.cache, allocation, 100), 0)
        joint.enqueue(e.cache, req)
        self.assertEqual(joint.commit_targets(e.cache, {"engine-hot": (0, 300, 0)}, 110), 2)
        self.assertEqual(e.tree._p3b_targets, {"engine-hot": (128, 200, 6), "engine-cold": (64, 110, 7)})
        joint.retire(e.cache, req)
        joint.retire(e.cache, req)
        joint.enqueue(e.cache, req)
        joint.issued(e.cache, "engine-hot", NS(storage_start=0, storage_hit_count=64))
        self.assertEqual(joint.commit_targets(e.cache, allocation, 120), 1)
        self.assertNotIn(req.cache_salt, e.tree._p3b_targets)
        self.assertEqual(e.events, [dict(event="p3b_retire", sid=req.cache_salt, rid=req.rid,
                                         had_target=True, remaining=1, issued_pending=0)])

    def test_early_arrival_and_unregistered_salts(self):
        e = engine()
        req = NS(cache_salt="engine-hot", rid="ready")
        other = NS(cache_salt="not-registered", rid="unknown")
        joint.enqueue(e.cache, req)
        joint.enqueue(e.cache, other)
        joint.retire(e.cache, other)
        self.assertEqual(e.events, [])
        self.assertEqual(e.tree._p3b_targets, {req.cache_salt: (0, 0, 5)})

    def test_absolute_endpoints_and_already_issued_order_survive_a_replan(self):
        e = engine()
        sids = ["engine-hot", "engine-cold"]
        ops = [NS(storage_start=192, storage_hit_count=64), NS(storage_start=64, storage_hit_count=64)]
        jobs = [(3, 2, 0, 1), (1, 0, 0, 1)]
        joint.ranked(e.cache, ops, sids, jobs, [1, 0], [1, 0])
        self.assertEqual(e.tree._p3b_targets, {sids[0]: (128, 0, 4), sids[1]: (0, 0, 3)})
        joint.issued(e.cache, sids[1], ops[1])
        joint.issued(e.cache, sids[1], ops[1])
        joint.ranked(e.cache, ops, sids, jobs, [0, 1], [2, 0])
        joint.commit_targets(e.cache, {}, 210)
        self.assertEqual(e.tree._p3b_targets, {sids[0]: (192, 0, 3), sids[1]: (128, 0, 0)})
        joint.issued(e.cache, sids[0], ops[0])
        joint.retire(e.cache, NS(cache_salt=sids[1], rid="first"))
        self.assertEqual(e.tree._p3b_targets, {sids[0]: (256, 0, 1)})
        self.assertEqual(e.events[-1]["issued_pending"], 1)
        with self.assertRaises(ValueError):
            joint.ranked(e.cache, ops, sids, jobs, [1, 0], [3, 0])

    def test_baseline_retention_has_no_predecessor_promotion(self):
        for policy in ("A", "MDD-Base", "TripleKV-Oracle"):
            with self.subTest(policy=policy):
                e = engine(policy)
                joint.commit_targets(e.cache, {"engine-hot": (64, 10, 1)}, 11)
                joint.issued(e.cache, "engine-hot", NS(storage_start=128, storage_hit_count=128))
                joint.ranked(e.cache, [NS(storage_start=128)], ["engine-hot"], [(4, 2, 0, 1)], [0], [2])
                self.assertEqual(e.tree._p3b_targets, {"engine-hot": (64, 10, 0)})

    def test_capacity_respects_visible_host_and_largest_job(self):
        jobs = [(4, 1, 0, 10), (2, 1, 0, 10)]
        for free, cap in [(0, 4), (3, 5), (6, 8)]:
            self.assertEqual(joint.demand_capacity(jobs, free, 8), cap)
        for free, pool in [(-1, 8), (7, 8), (0, 3)]:
            with self.assertRaises(ValueError):
                joint.demand_capacity(jobs, free, pool)


def load_hook(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(joint.BASE.is_dir(), "requires the frozen WSL runtime")
class InstalledTest(unittest.TestCase):
    hook: ModuleType
    owner: ModuleType
    physical: ModuleType
    installed: ModuleType

    @classmethod
    def setUpClass(cls):
        root = joint.build()
        cls.hook = load_hook(root / install.HOOK)
        cls.owner = load_hook(root / install.QUERY.with_name("p3b_owner.py"))
        cls.physical = load_hook(root / install.HOOK.with_name("p3b_physical.py"))
        cls.installed = load_hook(root / install.HOOK.with_name("p3b_joint.py"))
        compile((root / install.SCHED).read_text(), str(install.SCHED), "exec")

    def setUp(self):
        modules = {s: ModuleType(s) for s in ("sglang", "sglang.srt", "sglang.srt.mem_cache")}
        modules["sglang.srt.mem_cache.p3b_joint"] = self.installed
        setattr(modules["sglang.srt.mem_cache"], "p3b_joint", self.installed)
        isolated = patch.dict(sys.modules, modules)
        isolated.start()
        self.addCleanup(isolated.stop)

    def test_past_due_predecessor_blocks_hints_but_not_demand(self):
        e = engine()
        e.tree.leaf("engine-hot", 4)
        with patch.object(self.owner, "monotonic_ns", return_value=100_000):
            record = self.owner.commit(e.cache, e.executor, e.registered, 1, [("hot", 128, 90), ("cold", 0, 110)])
            self.assertEqual((record["active"], record["targets"]), (1, 2))
            record = self.owner.commit(e.cache, e.executor, e.registered, 2, [("cold", 0, 110)])
            self.assertEqual(record["carried"], 1)
        self.installed.issued(e.cache, "engine-hot", NS(storage_start=0, storage_hit_count=256))
        op = NS(storage_hit_count=128, token_ids=NS(cache_salt="engine-cold"), native_demands=set(), id=2)
        e.cache._p3b_allocating = op
        self.assertEqual(self.physical.evict(e.cache, 0, 128), 0)
        self.assertTrue(e.events[-1]["denied"])
        self.assertIsNotNone(e.events[-1]["rank"])
        op.native_demands = {"joined"}
        self.assertEqual(self.physical.evict(e.cache, 0, 128), 128)
        self.assertTrue(e.events[-1]["fallback"])
        self.assertEqual(e.events[-1]["predecessor_pages"], 2)
        self.installed.retire(e.cache, NS(cache_salt="engine-hot", rid="admitted"))
        self.assertEqual(e.events[-1]["remaining"], 1)
        self.assertNotIn("engine-hot", e.tree._p3b_targets)

    def test_installed_demand_ranking_and_issue(self):
        for policy in ("A", "TripleKV-Oracle", "MDD-Base", "Ours"):
            with self.subTest(policy=policy):
                e = engine(policy)
                e.executor._p3b_prefixes = (None, e.registered)
                batch = NS(_pending=lambda _: set(), _coverage=lambda *a: dict(gpu=[], host=[(0, 128)]))
                dispatch = self.hook.Dispatch(policy, 1, 10, resident.backend.choose, e.emit, e.executor, batch)
                e.cache._p3b_demand = dispatch
                e.cache.cache_controller.prefetch_buffer = Queue()
                e.free = 64
                ops = [NS(id=i, handle=i, token_ids=NS(cache_salt="engine-" + sid), storage_start=start,
                          storage_hit_count=64, request_id=sid, is_terminated=lambda: False)
                       for i, (sid, start) in enumerate([("hot", 128), ("cold", 0)])]
                e.cache.ongoing_prefetch = {op.handle: NS(operation=op) for op in ops}
                dispatch.order(e.cache, ops, lambda _: False)
                row = e.events[-1]
                self.assertEqual((row["capacity"], row["pool"], row["free"]), (3, 4, 1))
                self.assertEqual(row["ordered_sids"], [op.token_ids.cache_salt for op in ops])
                if policy in ("A", "TripleKV-Oracle"):
                    self.assertEqual(row["order"], [0, 1])
                if policy == "Ours":
                    self.assertEqual(e.tree._p3b_targets["engine-hot"][0], 64 * row["keep"][0])
                dispatch.issue(e.cache, ops[0])
                self.assertEqual(e.events[-1]["event"], "p3b_issue")
                if policy == "Ours":
                    self.assertEqual(e.tree._p3b_targets[row["ordered_sids"][0]][2], 0)
                else:
                    self.assertEqual(e.tree._p3b_targets, {})


if __name__ == "__main__":
    unittest.main()
