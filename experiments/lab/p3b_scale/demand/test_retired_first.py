"""Exercise the installed eviction code on a CPU-only tree."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

from p3b_scale.demand import physical, retired_first
from p3b_scale.demand.test_physical import Tree


class RetiredFirstTest(unittest.TestCase):
    runtime: dict

    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            module = root / retired_first.PHYSICAL
            module.parent.mkdir(parents=True)
            module.write_bytes(Path(physical.__file__).read_bytes())
            retired_first.apply(root)
            cls.runtime = {}
            exec(compile(module.read_bytes(), str(module), "exec"), cls.runtime)

    def setUp(self):
        self.tree = Tree()
        self.events: list[dict] = []
        self.free = 0
        self.state = NS(policy="Ours", _lifetime=NS(retired={"done"}),
                        emit=lambda name, **event: self.events.append(event))
        self.op = NS(id=1, token_ids=NS(cache_salt="read"), native_demands={"req"})
        self.cache = NS(tree_core=self.tree, tp_world_size=1, host_memory_mode="cache",
                        _p3b_demand=self.state, _p3b_allocating=self.op,
                        cache_controller=NS(mem_pool_host=NS(available_size=lambda: self.free)),
                        _apply_cache_action=lambda action: None, _apply_eviction_result=self.release)

    def release(self, result):
        self.free += result.tracker[0]

    def evict(self, pages=1):
        self.op.storage_hit_count = pages * 64
        self.runtime["evict"](self.cache, 0, pages * 64)
        return self.events[-1]

    def test_equal_level_reclaims_retired_before_older_live_for_all_policies(self):
        for policy in ("Ours", "MDD-Base", "TripleKV-Oracle", "CacheWise", "A"):
            with self.subTest(policy=policy):
                self.state.policy = policy
                self.tree = self.cache.tree_core = Tree()
                self.free = 0
                self.tree.leaf("live", 1)
                self.tree.leaf("done", 2)
                event = self.evict()
                self.assertEqual(event["victims"][0]["sid"], "done")
                self.assertTrue(event["victims"][0]["retired"])
                self.assertEqual(event["retired_available_pages"], 2)
                self.assertEqual(event["retired_freed_pages"], 1)
                self.assertEqual(event["retired_bypass_pages"], 0)

    def test_locked_retired_leaf_is_never_credited(self):
        self.tree.leaf("done", 3).component_data[0].host_lock_ref = 1
        self.tree.leaf("live", 1)
        event = self.evict()
        self.assertEqual(event["retired_available_pages"], 0)
        self.assertFalse(event["victims"][0]["retired"])
        self.assertEqual(event["retired_bypass_pages"], 0)

    def test_only_exposed_leaf_is_credited_but_new_ancestor_can_be_freed(self):
        self.tree.leaf("live", 2)
        self.tree.leaf("done", 1, self.tree.leaf("done", 2))
        event = self.evict(3)
        self.assertEqual(event["retired_available_pages"], 1)
        self.assertEqual(event["retired_freed_pages"], 3)
        self.assertEqual(event["retired_bypass_pages"], 0)

    def test_retirement_never_overrides_native_priority_or_strict_refusal(self):
        self.tree.leaf("live", 1)
        node = self.tree.leaf("done", 3)
        self.tree.control_state.host_priorities = {node.component_data[0].host_value[0]: 10}
        self.op.native_demands.clear()
        refused = self.evict(4)
        self.assertTrue(refused["denied"])
        self.assertEqual(refused["retired_available_pages"], 2)
        self.assertEqual(refused["retired_freed_pages"], 0)
        self.assertFalse(refused["victims"])
        event = self.evict(3)
        self.assertEqual([v["sid"] for v in event["victims"]], ["done", "live"])
        self.assertEqual(event["retired_freed_pages"], 2)
        self.assertEqual(event["protected_pages"], 0)
        self.assertEqual(event["retired_bypass_pages"], 0)
