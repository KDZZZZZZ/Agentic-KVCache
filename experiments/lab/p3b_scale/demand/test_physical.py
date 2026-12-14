"""Regression checks for owner-side page cuts. No model, CUDA or worker threads."""
import ast
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest

from p3b_scale.demand import physical


class Key:
    def __init__(self, sid, length):
        self.cache_salt = sid
        self.length = length

    def __len__(self):
        return self.length


class Node:
    def __init__(self, parent=None, sid="", pages=0, base=0):
        self.id = base
        self.parent = parent
        self.children: dict = {}
        self.key = Key(sid, pages * 64)
        self.component_data = [NS(host_value=list(range(base, base + len(self.key))), value=None,
                                  host_lock_ref=0, lock_ref=0)]
        self.write_through_pending_id = self.load_back_pending_id = None
        self.write_back_queued = False
        self.evicted = self.backuped = True
        if parent:
            parent.children[self.id] = self


class Tree:
    component_types = (0,)
    is_write_back = False
    page_size = 64

    def __init__(self):
        self.root_node = Node()
        self.control_state = NS(host_priorities={})
        self.components_by_type = [NS(_ensure_eviction_strategy=lambda: None,
                                      session_ref_eviction_strategy=lambda n: n.id)]
        self.evictable_host_leaves: set = set()
        self._p3b_targets: dict = {}
        self.counter = 0

    def leaf(self, sid, pages, parent=None):
        self.counter += 4096
        leaf = Node(parent or self.root_node, sid, pages, self.counter)
        self.evictable_host_leaves.discard(parent)
        self.evictable_host_leaves.add(leaf)
        return leaf

    def _is_host_leaf(self, node):
        return not node.children and physical._eligible(self, node, 0)

    def _split_node(self, key, node, cut):
        del node.parent.children[node.id]
        parent = self.leaf(key.cache_salt, cut // 64, node.parent)
        parent.component_data[0].host_value = node.component_data[0].host_value[:cut]
        self.evictable_host_leaves.remove(parent)
        node.parent = parent
        parent.children[node.id] = node
        node.component_data[0].host_value = node.component_data[0].host_value[cut:]
        node.key = Key(key.cache_salt, len(key) - cut)
        return parent, "split"

    def evict_host_leaf(self, node_id):
        node, = [n for n in self.evictable_host_leaves if n.id == node_id]
        if not self._is_host_leaf(node):
            raise AssertionError("Invalid native eviction")
        self.evictable_host_leaves.remove(node)
        parent = node.parent
        del parent.children[node.id]
        if self._is_host_leaf(parent):
            self.evictable_host_leaves.add(parent)
        return NS(tracker={0: len(node.key)})


class PhysicalTest(unittest.TestCase):
    def setUp(self):
        self.tree = Tree()
        self.free = 0
        self.events: list = []
        self.actions: list = []
        self.op = NS(storage_hit_count=128, id=7, token_ids=NS(cache_salt="read"))
        self.cache = NS(tree_core=self.tree, tp_world_size=1, host_memory_mode="cache",
                        _p3b_demand=NS(policy="Ours", emit=lambda e, **d: self.events.append(dict(event=e, **d))),
                        cache_controller=NS(mem_pool_host=NS(available_size=lambda: self.free)),
                        _p3b_allocating=self.op, _apply_cache_action=self.actions.append,
                        _apply_eviction_result=self.release)
        self.clock = patch.object(physical, "monotonic_ns", return_value=100_000)
        self.clock.start()
        self.addCleanup(self.clock.stop)

    def release(self, result):
        self.free += result.tracker[0]

    def test_partial_free_space_only_trims_shortfall(self):
        self.cache._p3b_demand.policy = "A"
        leaf = self.tree.leaf("a", 4)
        self.free = 128
        self.op.storage_hit_count = 192
        self.assertEqual(physical.evict(self.cache, 0, 192), 64)
        self.assertEqual(self.free, 192)
        self.assertEqual(len(leaf.parent.key), 192)
        self.assertEqual(self.actions, ["split"])
        self.assertEqual(self.events[0]["victims"][0]["start_token"], 192)
        self.assertEqual(self.events[0]["shortfall_pages"], 1)

    def test_soft_priority_demand_releases_minimum(self):
        retained = self.tree.leaf("retained", 4)
        self.tree.leaf("unprotected", 1)
        self.tree.control_state.host_priorities = {slot: 10 for slot in retained.component_data[0].host_value[::64]}
        self.assertEqual(physical.evict(self.cache, 0, 128), 128)
        event, = self.events
        self.assertTrue(event["fallback"])
        self.assertEqual(event["protected_pages"], 1)
        self.assertEqual([x["sid"] for x in event["victims"]], ["unprotected", "retained"])
        self.assertEqual(len(retained.parent.key), 192)

    def test_atomic_prefetch_refusal_and_demand_promotion(self):
        self.op.native_demands = set()
        self.tree.leaf("unprotected", 1)
        self.tree.leaf("mine", 3)
        self.tree._p3b_targets = {"mine": (192, 101, 0)}
        self.assertEqual(physical.evict(self.cache, 0, 128), 0)
        self.assertTrue(self.op._p3b_keep_blocked)
        self.assertEqual(self.events[0]["victims"], [])
        self.assertTrue(self.events[0]["denied"])
        self.assertEqual(len(self.tree.evictable_host_leaves), 2)
        self.assertEqual(self.free, 0)
        self.op.native_demands.add("arrived")
        self.assertEqual(physical.evict(self.cache, 0, 128), 128)
        self.assertEqual(self.events[1]["protected_pages"], 1)
        self.assertTrue(self.events[1]["fallback"])

    def test_predecessors_and_expiry(self):
        self.op.native_demands = set()
        self.tree._p3b_targets = {"read": (0, 200, 1), "earlier": (0, 200, 0), "expired": (128, 100, 0)}
        self.tree.leaf("earlier", 2)
        self.tree.leaf("expired", 2)
        self.assertEqual(physical.evict(self.cache, 0, 128), 128)
        self.assertEqual(self.events[0]["victims"][0]["sid"], "expired")
        self.free = 0
        self.assertEqual(physical.evict(self.cache, 0, 128), 0)
        self.assertTrue(self.events[1]["denied"])

    def test_other_policies_use_targets_and_keep_soft_fallback(self):
        self.cache._p3b_demand.policy = "TripleKV-Oracle"
        self.op.native_demands = set()
        self.tree._p3b_targets = {"read": (0, 200, 2), "x": (64, 200, 0)}
        self.tree.leaf("x", 2)
        self.assertEqual(physical.evict(self.cache, 0, 128), 128)
        self.assertEqual(self.events[0]["protected_pages"], 1)
        self.assertEqual(self.events[0]["predecessor_pages"], 0)

    def test_absolute_cut_through_two_nodes_and_backup_deficit(self):
        self.cache._p3b_allocating = None
        self.free = 64
        self.tree._p3b_targets = {"x": (128, 101, 0)}
        parent = self.tree.leaf("x", 3)
        self.tree.leaf("x", 1, parent)
        self.assertEqual(physical.evict(self.cache, 0, 128), 128)
        self.assertEqual(len(parent.parent.key), 128)
        self.assertEqual(self.events[0]["kind"], "other")
        self.assertEqual(self.events[0]["protected_pages"], 0)
        self.assertEqual([x["start_token"] for x in self.events[0]["victims"]], [192, 128])

    def test_locks_gpu_duplicates_and_transactions_are_never_victims(self):
        for field in ("host_lock_ref", "lock_ref", "value"):
            setattr(self.tree.leaf(field, 4).component_data[0], field, 1)
        for field in ("write_through_pending_id", "load_back_pending_id", "write_back_queued"):
            setattr(self.tree.leaf(field, 4), field, 1)
        self.assertEqual(physical.evict(self.cache, 0, 128), 0)
        self.assertEqual(len(self.tree.evictable_host_leaves), 6)
        self.tree.is_write_back = True
        with self.assertRaises(RuntimeError):
            physical.evict(self.cache, 0, 128)

    @unittest.skipUnless(physical.BASE.exists(), "requires the frozen WSL runtime")
    def test_installed_hint_decline_releases_anchor(self):
        from p3b_scale.demand.install import READS
        root = physical.build()
        self.assertEqual(root, physical.build())
        tree = ast.parse((root / READS).read_text())
        fn, = (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_allocate_host_local")
        scope: dict = {"Status": NS(DEFERRED="deferred")}
        # Only the event sink is replaced; the installed allocation path runs unchanged.
        import sys
        with patch.dict(sys.modules, {"sglang.srt.mem_cache.experiment_io": NS(event=lambda *a, **kw: None)}):
            exec(compile(ast.Module(body=[fn], type_ignores=[]), str(READS), "exec"), scope)
            self.tree.leaf("x", 4)
            self.tree._p3b_targets = {"x": (256, 200, 1)}
            self.op.native_demands = set()
            job = NS(operation=self.op, handle=7)
            self.cache.ongoing_prefetch = {7: NS(anchor_lock_params="held")}
            self.cache.kv_control_service = NS(control=NS(_clock=lambda: 1))
            self.cache.evict_host = lambda count: physical.evict(self.cache, 0, count)
            owner = NS(cache=self.cache, _has_live_interest=lambda j: True, _host_reclaim_retry_at=0,
                       _release_query_anchor=self.actions.append)
            self.assertEqual(scope["_allocate_host_local"](owner, job, 128), (None, 128))
            self.assertEqual(self.actions, [job])
            self.assertEqual(job.failure_status, "deferred")
            self.assertEqual(owner._host_reclaim_retry_at, 0)
            self.assertEqual(self.free, 0)
