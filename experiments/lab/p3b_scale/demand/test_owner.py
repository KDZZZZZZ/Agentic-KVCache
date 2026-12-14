"""Validate atomic owner updates and their effect on real controller decisions."""
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest

from p3b_scale.demand import owner, physical, resident, window
from p3b_scale.demand.test_physical import Tree
from p3b_scale.demand.test_window import FakeEngine
from gpu_replay import Wait


class OwnerEngine(FakeEngine):
    capacity = 4

    def __init__(self, policy="Ours"):
        super().__init__()
        self.policy = policy
        self.events: list = []
        self.executor = NS(cache_salt_transform=lambda sid: "engine-" + sid)
        self.registered = {sid: NS(content=NS(token_ids=[1] * 256)) for sid in ("hot", "cold", "other")}
        self.tree = Tree()
        self.free = 0
        self.pool = NS(size=self.capacity * self.page, available_size=lambda: self.free)
        self.cache = NS(page_size=self.page, tree_core=self.tree, tp_world_size=1, host_memory_mode="cache",
                        cache_controller=NS(mem_pool_host=self.pool), _apply_eviction_result=self.release,
                        _apply_cache_action=lambda action: self.emit("split", action=action),
                        _p3b_demand=NS(policy=policy, executor=self.executor, emit=self.emit))
        self.stale = False
        self.coverage = {"hot": dict(gpu=[], host=[(0, 256)]), "cold": dict(gpu=[], host=[])}
        self.busy: list = []

    def release(self, result):
        self.free += result.tracker[0]

    def emit(self, event, **details):
        self.events.append(dict(event=event, **details))

    def commit(self, version, rows):
        return owner.commit(self.cache, self.executor, self.registered, version, rows)

    async def control(self, kind, **data):
        if kind != "residency_batch":
            if kind == "submit":
                # A real submission must follow the owner's acceptance.
                if not getattr(self.tree, "_p3b_version", 0):
                    raise AssertionError("Read before retention commit")
            return await super().control(kind, **data)
        if "allocation" in data:
            self.calls.append("commit")
            response = self.commit(data["plan_id"], data["allocation"])
            if self.stale:
                response["plan_id"] -= 1
            return response
        self.calls.append("observe")
        return dict(coverage={s: self.coverage[s] for s in data["sids"] if s not in self.busy},
                    host_free_tokens=self.free, unavailable=self.busy, owner_us=5)


class OwnerCommitTest(unittest.TestCase):
    def setUp(self):
        self.engine = OwnerEngine()
        clock = patch.object(owner, "monotonic_ns", return_value=100_000)
        clock.start()
        self.addCleanup(clock.stop)

    def test_exact_capacity_expiry_ranks_and_replacement(self):
        e = self.engine
        result = e.commit(3, [("cold", 256, 100), ("hot", 256, 200), ("other", 0, 201)])
        self.assertEqual(result, dict(plan_id=3, active=2, keep_pages=4, applied_us=100))
        self.assertEqual(e.tree._p3b_targets, {"engine-hot": (256, 200, 1), "engine-other": (0, 201, 2)})
        self.assertEqual(e.events, [dict(event="p3b_allocation", **result)])
        self.assertEqual(e.commit(4, [("cold", 64, 99)])["active"], 0)
        self.assertEqual(e.tree._p3b_targets, {})
        self.assertEqual(e.commit(5, [])["keep_pages"], 0)
        self.assertEqual(e.tree._p3b_version, 5)

    def test_invalid_update_never_partially_replaces_the_current_plan(self):
        e = self.engine
        e.commit(7, [("hot", 128, 200)])
        previous = e.tree._p3b_targets
        for row in [("cold", 257, 200), ("cold", 320, 200), ("cold", -64, 200), ("cold", 64, -1),
                    ("unknown", 0, 200), ("hot", 0, 200), ("cold", 192, 200), ("cold", 1, 200)]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                e.commit(8, [("hot", 128, 200), row])
            self.assertIs(e.tree._p3b_targets, previous)
        for version in (7, 6, 0, -1):
            with self.subTest(version=version), self.assertRaises(ValueError):
                e.commit(version, [])
        with self.assertRaises(ValueError):
            owner.commit(e.cache, NS(), e.registered, 8, [])
        e.executor.cache_salt_transform = lambda sid: "collision"
        with self.assertRaises(ValueError):
            e.commit(8, [("cold", 0, 200), ("hot", 0, 201)])
        self.assertEqual(len(e.events), 1)
        self.assertIs(e.tree._p3b_targets, previous)
        self.assertEqual(e.tree._p3b_version, 7)

    def test_plain_keys_and_other_policies_have_no_predecessor_rank(self):
        e = OwnerEngine("TripleKV-Oracle")
        del e.executor.cache_salt_transform
        e.commit(1, [("cold", 0, 200), ("hot", 128, 201)])
        self.assertEqual(e.tree._p3b_targets, {"cold": (0, 200, 0), "hot": (128, 201, 0)})

    def test_predecessor_is_released_at_deadline_without_a_new_commit(self):
        e = self.engine
        e.tree.leaf("engine-hot", 4)
        e.commit(1, [("hot", 0, 200), ("cold", 0, 300)])
        for now, expected in [(199, 0), (200, 128)]:
            e.cache._p3b_allocating = NS(storage_hit_count=128, native_demands=set(), id=now,
                                         token_ids=NS(cache_salt="engine-cold"))
            with patch.object(physical, "monotonic_ns", return_value=now * 1000):
                self.assertEqual(physical.evict(e.cache, 0, 128), expected)
            self.assertEqual(e.events[-1]["denied"], not expected)
        self.assertEqual(e.tree._p3b_version, 1)

    def test_retention_converts_host_relative_to_absolute_tokens(self):
        seen = [(NS(sid="a", due=70), 2, 5), (NS(sid="b", due=80), 1, 3)]
        plan = NS(order=[1, 0], keep=[2, 0])
        self.assertEqual(resident.retention(plan, None, seen, 64), [("b", 0, 80), ("a", 256, 70)])
        self.assertEqual(resident.retention(plan, {"priority": [0, 2]}, seen, 64),
                         [("b", 192, 80), ("a", 0, 70)])

    def test_capacity_accounts_for_visible_pages_and_largest_request(self):
        jobs = [(4, 2, 1, 1), (2, 1, 1, 1)]
        self.assertEqual(resident.capacity(jobs, 0, 8), 4)
        self.assertEqual(resident.capacity(jobs, 2, 8), 5)
        self.assertEqual(resident.capacity(jobs, 5, 8), 8)
        for free in (-1, 6):
            with self.assertRaises(ValueError):
                resident.capacity(jobs, free, 8)


class ResidentTickTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        for module, attr, now in [(resident, "clock", 100), (window, "clock", 100),
                                  (owner, "monotonic_ns", 100_000), (physical, "monotonic_ns", 100_000)]:
            fixed = patch.object(module, attr, return_value=now)
            fixed.start()
            self.addCleanup(fixed.stop)

    @staticmethod
    def setup_wave(policy="Ours"):
        engine = OwnerEngine(policy)
        controller = resident.Resident(engine, policy, 1, 16, engine.emit)
        controller.wait(Wait("hot", [1] * 256, 2100, 10))
        controller.wait(Wait("cold", [2] * 128, 1200, 10))
        return engine, controller

    async def test_real_planner_commit_before_prefetch_then_physical_tail_cut(self):
        e, ctl = self.setup_wave()
        leaf = e.tree.leaf("engine-hot", 4)
        await ctl.tick()
        self.assertEqual(e.calls, ["observe", "commit", "submit", "query", "ack"])
        self.assertEqual(e.tree._p3b_targets, {"engine-cold": (0, 1200, 0), "engine-hot": (128, 2100, 1)})
        self.assertEqual(e.envelope["actions"][0]["payload"]["target"]["cache_salt"], "cold")
        self.assertIsNone(ctl.pin_task)
        e.cache._p3b_allocating = NS(storage_hit_count=128, native_demands=set(), id=7,
                                     token_ids=NS(cache_salt="engine-cold"))
        self.assertEqual(physical.evict(e.cache, 0, 128), 128)
        self.assertEqual(len(leaf.parent.key), 128)
        self.assertEqual(e.events[-1]["protected_pages"], 0)
        self.assertEqual(e.events[-1]["cuts"], 1)
        self.assertEqual(e.events[-1]["victims"][0]["start_token"], 128)

    async def test_reused_hot_decision_and_busy_session(self):
        e, ctl = self.setup_wave()
        e.busy = ["cold"]
        await ctl.tick()
        self.assertEqual(e.tree._p3b_targets, {"engine-hot": (256, 2100, 0)})
        e.busy = []
        ctl.arrive("cold")
        await ctl.tick()
        await ctl.tick()
        self.assertEqual(e.calls, ["observe", "commit", "observe", "commit", "observe"])
        self.assertEqual(e.events[-1]["event"], "hot_reuse")
        self.assertEqual(e.tree._p3b_version, 2)

    async def test_native_and_stale_reply_do_not_submit(self):
        e, ctl = self.setup_wave("A")
        await ctl.tick()
        self.assertEqual(e.calls, ["observe"])
        e, ctl = self.setup_wave()
        e.stale = True
        with self.assertRaisesRegex(RuntimeError, "Stale allocation reply"):
            await ctl.tick()
        self.assertEqual(e.calls, ["observe", "commit"])
