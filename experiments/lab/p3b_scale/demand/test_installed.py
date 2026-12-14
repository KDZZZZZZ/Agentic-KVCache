"""Run separately in the pinned WSL venv. Exercise the real owner drain loop."""
import os
from queue import Queue
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from p3b_scale.demand import install


@unittest.skipUnless(install.BASE.is_dir(), "requires the pinned WSL runtime")
class InstalledTest(unittest.TestCase):
    def test_namespaced_parked_hits(self):
        root = install.build()
        with patch.dict(os.environ, KV_P3B_PAGE_US="11336", KV_P3B_USE_US="3624543"), \
                patch.object(sys, "path", [str(root / "python"), *sys.path]):
            from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
            from sglang.srt.mem_cache.unified_cache import control_storage_reads as native
            from sglang.srt.mem_cache import p3b_demand as hook
            from sglang.srt.managers.kv_control.key_namespace import encode_cache_salt

            def encode(key):
                return encode_cache_salt("test-weights", key)

            for policy in ("A", "Ours", "MDD-Base", "TripleKV-Oracle"):
                os.environ["KV_P3B_POLICY"] = policy
                cc = NS(prefetch_buffer=Queue(), prefetch_completion_sync_groups=(), mem_pool_host=NS(size=4096))
                cache = NS(page_size=64, cache_controller=cc, _native_storage_reads=lambda: object(),
                           host_memory_mode="cache", tree_core=NS(component_types=(ComponentType.FULL,)),
                           _prefetch_outcome_stats={"declined_rate_limited": 0})
                ops = [NS(id=j, request_id="r" + str(j), token_ids=NS(cache_salt=encode(str(j))),
                          handle=j, storage_start=0, storage_hit_count=m * 64, is_terminated=lambda: False)
                       for j, m in enumerate([12, 2, 6])]
                cache.ongoing_prefetch = {op.handle: NS(operation=op) for op in ops}
                owner = NS(_p3b_prefixes=(None, {"0": ops[0]}), cache_salt_transform=encode)
                hook.activate(cache, owner)
                owner._p3b_prefixes = (None, {str(op.id): op for op in ops})
                hook.activate(cache, owner)

                def alloc(op):
                    if native.read_staging_backpressured(op, cc):
                        return False
                    if op.id == denied:
                        op.host_allocation_deferred = "host"
                        return False
                    cache._p3b_demand.issue(cache, op)
                    cc.prefetch_buffer.put(op.id)
                    return True

                denied = None
                native.drain_parked_read_hits(cache, ops, alloc)
                first = 1 if policy in ("Ours", "MDD-Base") else 0
                self.assertEqual(ops.pop(0).id, first)
                self.assertEqual([op.host_allocation_deferred for op in ops], ["io", "io"])
                native.drain_parked_read_hits(cache, ops, alloc)
                self.assertEqual(cache._p3b_demand.epoch, 1)
                self.assertEqual(cc.prefetch_buffer.get_nowait(), first)
                denied = ops[0].id
                native.drain_parked_read_hits(cache, ops, alloc)
                self.assertEqual(cache._p3b_demand.epoch, 2)
                self.assertEqual(ops[0].host_allocation_deferred, "host")
                self.assertEqual(cc.prefetch_buffer.get_nowait(), ops[1].id)
