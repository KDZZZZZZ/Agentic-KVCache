from pathlib import Path
import sys
from types import MethodType, SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from p3b_scale.demand import report_demand as report, retire_guard


class RetireTest(unittest.TestCase):
    def setUp(self):
        self.sid = report.cache_salt("weight", "a")
        self.records = [dict(event="p3b_retire", sid=self.sid)]
        self.op = NS(token_ids=NS(cache_salt=self.sid), native_demands=set(), native_query_done=True,
                     id=10, storage_hit_count=1024, handle=1)
        self.info = NS(operation=self.op, host_indices=None)

        def revoke(handle):
            self.cache.ongoing_prefetch.pop(handle).operation.native_quiescent = True

        def emit(event, **kw):
            self.records.append(dict(event=event, **kw))

        owner = NS(_lifetime=NS(retired={self.sid}), emit=emit)
        self.cache = NS(page_size=64, _p3b_demand=owner, ongoing_prefetch={1: self.info},
                        revoke_pending_prefetch=revoke)
        self.client = [dict(event="action_end", kind="prefetch", sid="a",
                            update=dict(status="deferred", code="retired_prefix", quiescent=True))]

    def test_retired_only_when_pure_uncommitted_and_receipted(self):
        self.assertTrue(retire_guard.discard(self.cache, self.op, self.info))
        result = report.audit_retirement(self.records, self.client, "weight", True)
        self.assertEqual(result["obsolete_blocked_pages"], 16)
        with self.assertRaisesRegex(ValueError, "terminal"):
            report.audit_retirement(self.records, [], "weight", True)
        self.records.append(dict(event="p3b_host_evict", op_id=10))
        with self.assertRaisesRegex(ValueError, "allocated"):
            report.audit_retirement(self.records, self.client, "weight", True)

    def test_never_cancel_a_demand_or_a_live_wait(self):
        for demands in (None, {"real-consumer"}):
            self.op.native_demands = demands
            self.assertFalse(retire_guard.discard(self.cache, self.op, self.info))
        self.op.native_demands = set()
        self.cache._p3b_demand._lifetime.retired.clear()
        self.assertFalse(retire_guard.discard(self.cache, self.op, self.info))
        self.assertIn(1, self.cache.ongoing_prefetch)

    def test_cannot_discard_a_staged_read(self):
        self.info.host_indices = [1]
        with self.assertRaisesRegex(ValueError, "uncommitted"):
            retire_guard.discard(self.cache, self.op, self.info)

    @unittest.skipUnless(Path("/var/tmp/agentic-kv-p3b-global-9b18c858b9ca").is_dir(), "pinned WSL runtime")
    def test_installed_native_revoke_and_status(self):
        # Run alone in WSL. Exercise the pinned owner release and status code
        # even when no obsolete dispatch happened to race the measured wave.
        from p3b_scale.demand import guarded
        root, _ = guarded.build()
        with patch.object(sys, "path", [str(root / "python"), *sys.path]):
            from sglang.srt.mem_cache import p3b_retire_guard, unified_radix_cache
            from sglang.srt.mem_cache.unified_cache import control_storage_reads as reads
            self.assertTrue(Path(reads.__file__).is_relative_to(root))
            native = unified_radix_cache.UnifiedRadixCache
            cache = self.cache
            cache.revoke_pending_prefetch = MethodType(native.revoke_pending_prefetch, cache)
            cache._retire_ongoing_prefetch = MethodType(native._retire_ongoing_prefetch, cache)
            cache.cache_controller = Mock(prefetch_tokens_occupied=1024)
            cache.buffer_pipeline = None
            cache._finish_storage_prefetch = Mock()
            cache._prefetch_occupied_span = Mock(return_value=1024)
            cache.dec_host_lock_ref = Mock()
            self.info.prefetch_key = "full"
            self.info.anchor_lock_params = "lock"
            self.info.anchor_node_id = 77
            self.info.comp_xfers = {}
            self.op.native_quiescent = False
            self.assertTrue(p3b_retire_guard.discard(cache, self.op, self.info))
            cache.dec_host_lock_ref.assert_called_once_with(77, "lock")
            self.assertEqual(cache.cache_controller.prefetch_tokens_occupied, 0)
            self.assertTrue(self.op.native_quiescent)
            job = NS(operation=self.op, demands=set())
            reads.StorageCacheReads._observe_cold_result(None, job)
            self.assertEqual(job.failure_status, reads.Status.DEFERRED)
            self.assertEqual(job.failure[0], "retired_prefix")

    def test_unprotected_history_is_measured_but_guard_fails_closed(self):
        issued = dict(event="p3b_issue", op_id=10, sid=self.sid, pages=16, speculative=True)
        history = self.records + [issued]
        self.assertEqual(report.audit_retirement(history, [], "weight", False)["obsolete_pages"], 16)
        with self.assertRaisesRegex(ValueError, "after admission"):
            report.audit_retirement(history, [], "weight", True)
        before = [issued] + self.records + [dict(event="p3b_read", op_id=10)]
        self.assertEqual(report.audit_retirement(before, [], "weight", True)["obsolete_issues"], 0)
