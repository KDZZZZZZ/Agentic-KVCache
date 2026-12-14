"""Dispatch invariants independent of GPU availability."""
from queue import Queue
from types import SimpleNamespace as NS
import unittest

import methods
from p3b_scale.demand.engine_hook import Dispatch, extent


def speculative(op):
    return getattr(op, "native_demands", None) == []


class AdmissionQueue(list):
    def reorder(self, values):
        self[:] = values


class DispatchTest(unittest.TestCase):
    def setUp(self):
        self.events: list[dict] = []
        self.ctrl = NS(prefetch_buffer=Queue(), mem_pool_host=NS(size=64 * 64))
        self.cache = NS(page_size=64, cache_controller=self.ctrl, ongoing_prefetch={})
        self.executor = NS(_p3b_prefixes=(None, {}), cache_salt_transform=lambda key: "engine-" + key)
        self.batch = NS(_pending=lambda owner: set(), _coverage=lambda owner, target, pending: target)
        self.ops = [self.make_op(j, m) for j, m in enumerate((12, 2, 6))]

    def make_op(self, j, pages):
        op = NS(id=j, request_id=f"r{j}", token_ids=NS(cache_salt=f"engine-{j}"), handle=j,
                storage_start=0, storage_hit_count=pages * 64, is_terminated=lambda: False)
        self.executor._p3b_prefixes[1][str(j)] = None
        self.cache.ongoing_prefetch[j] = NS(operation=op)
        return op

    def state(self, policy="Ours", decide=methods.decide):
        def emit(event, **fields):
            self.events.append(dict(event=event, **fields))
        return Dispatch(policy, 11336, 3624543, decide, emit, self.executor, self.batch)

    def test_namespaced_actual_planners_and_fifo(self):
        for policy in ("A", "TripleKV-Oracle", "MDD-Base", "Ours"):
            with self.subTest(policy=policy):
                state = self.state(policy)
                ops = self.ops.copy()
                state.order(self.cache, ops, speculative)
                self.assertEqual([x.id for x in ops], [0, 1, 2] if policy in ("A", "TripleKV-Oracle")
                                 else [1, 2, 0])
                self.assertEqual(self.events[-1]["sids"], ["engine-0", "engine-1", "engine-2"])
                state.issue(self.cache, ops[0])
                self.assertEqual(self.events[-1]["epoch"], 1)

    def test_chunk_refresh_and_colliding_keys(self):
        state = self.state()
        extra = self.make_op(3, 1)
        state.register(self.executor)
        ops = [self.ops[0], extra]
        state.order(self.cache, ops, speculative)
        self.assertIs(ops[0], extra)
        self.executor.cache_salt_transform = lambda x: "duplicate"
        with self.assertRaises(ValueError):
            state.register(self.executor)

    def test_stale_terminated_unknown_zero_and_busy(self):
        for why in ("stale", "cancel", "unknown", "empty", "busy"):
            with self.subTest(why=why):
                head = self.make_op(4, 13)
                ops = [head, self.ops[1]]
                if why == "stale":
                    self.cache.ongoing_prefetch[4].operation = None
                if why == "cancel":
                    head.is_terminated = lambda: True
                if why == "unknown":
                    head.token_ids.cache_salt = "other"
                if why == "empty":
                    head.storage_hit_count = 0
                if why == "busy":
                    self.ctrl.prefetch_buffer.put("committed")
                self.state().order(self.cache, ops, speculative)
                self.assertIs(ops[0], head)
                self.assertEqual(self.events, [])
                self.assertEqual(head.p3b_epoch, 0)

    def test_merged_demand_and_pure_hint(self):
        head, hint, joined = self.ops
        hint.native_demands = []
        joined.native_demands = [NS(rid="z"), NS(rid="a")]
        state = self.state()
        ops = [hint, head, joined]
        state.order(self.cache, ops, speculative)
        self.assertEqual(ops, [joined, head, hint])
        state.issue(self.cache, joined)
        self.assertEqual(self.events[-1]["demand_rids"], ["a", "z"])
        state.issue(self.cache, hint)
        self.assertEqual(self.events[-1]["demand_rids"], [])
        self.assertEqual(self.events[-1]["epoch"], 0)

    def test_repeated_session_and_bad_permutation(self):
        ops = self.ops.copy()
        ops[0].token_ids.cache_salt = "engine-1"
        self.state().order(self.cache, ops, speculative)
        self.assertEqual(self.events[-1]["reason"], "repeated_session")
        with self.assertRaises(ValueError):
            self.state(decide=lambda *a: NS(order=[0, 0])).order(self.cache, ops[1:], speculative)

    def test_host_projection_and_missing_coverage(self):
        self.assertEqual(extent([(128, 256), (0, 64), (32, 100)]), 100)
        self.ops[0].storage_start = self.ops[1].storage_start = 192
        self.executor._p3b_prefixes[1]["0"] = dict(gpu=[(0, 64)], host=[(0, 192)])
        self.state().order(self.cache, self.ops, speculative)
        self.assertEqual(self.events[-1]["jobs"][:2], [(14, 2, 0, 3624543), (2, 0, 0, 3624543)])
        self.assertEqual(self.events[-1]["residual_only"], [1])
        self.ctrl.mem_pool_host.size = 64
        with self.assertRaises(ValueError):
            self.state().order(self.cache, self.ops, speculative)

    def test_admission_only_moves_participants_and_preserves_issue_order(self):
        for policy in ("A", "TripleKV-Oracle", "MDD-Base", "Ours"):
            ops = self.ops.copy()
            state = self.state(policy)
            state.order(self.cache, ops, speculative)
            state.issue(self.cache, ops[1])  # E.g. native allocation skipped the head.
            state.issue(self.cache, ops[0])
            original = ["r0", "hot", "r1", "r2"]
            q = AdmissionQueue(NS(rid=r) for r in original)
            state.admit(q)
            expected = original if policy in ("A", "TripleKV-Oracle") else ["r2", "hot", "r1", "r0"]
            self.assertEqual([r.rid for r in q], expected)
