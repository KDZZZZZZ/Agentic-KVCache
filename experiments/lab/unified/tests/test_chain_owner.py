"""A client receipt can precede release or arrive after its next deadline."""
from dataclasses import replace
import os
import tempfile
import unittest
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

from unified.backends.sglang import owner
from unified.backends.sglang.chain_owner import Chain
from unified.core.events import Recorder
from unified.core.plan import Plan
from unified.core.state import RequestState, TierState
from unified.executor.scheduler import Scheduler
from unified.protocols.chain import chain


class ChainLifecycle(unittest.TestCase):
    def test_register_before_disk_flush_and_verify_all_pages_at_end(self):
        c = object.__new__(Chain)
        c.sessions = {"a": dict(inputs=[[0]*128], gaps=[5], targets=[2], estimate=8)}
        c.channel, c.pending, c.writing, c.expected = None, {}, {}, set()
        store = Obj(batch_exists=Mock(return_value=1))
        b = Obj(page=64, hashes={"a": ["x", "y"]}, prefix=lambda k, x: x, set_prefix=Mock(),
                write_reserved=0, controller=Obj(storage_backend=store), transfers_pending=lambda: False)
        state = Obj(backend=b, rows={"a": RequestState("a", 1, 0, 0, phase="idle")}, resume_turn=Mock())
        with patch("unified.backends.sglang.chain_owner.receipts", return_value=[("a", 0, 110)]):
            c.register(state, 11, 100)
        store.batch_exists.assert_not_called()
        state.resume_turn.assert_called_once_with("a", 15, 8, pages=2, now=11)
        # A missing physical page still invalidates the run, even with a full GPU hit.
        self.assertRaises(RuntimeError, c.drained, b)
        store.batch_exists.return_value = 2
        self.assertTrue(c.drained(b))

    def test_queued_writes_cannot_share_slots_with_reads(self):
        slots = [16]
        def room(key, turn, count, purpose, *, commit=True, allowed=True):
            pages = b.write_reserved + count
            if not allowed or pages > slots[0] + 4:
                return False
            if commit:
                slots[0] = max(slots[0], pages)
            return True
        b = Obj(page=64, write_reserved=0, prefix=lambda k, x: x)
        s = Obj(backend=b, capacity=Obj(request=room))
        c = object.__new__(Chain)
        c.sessions = {"a": dict(inputs=[[0]*1024]), "b": dict(inputs=[[0]*512])}
        c.writing = {}
        c.window = 80
        self.assertTrue(c.allow("a", 0, s))
        c.admitted("a", 0, s)
        self.assertFalse(c.allow("b", 0, s))
        self.assertEqual(slots[0], 16)
        self.assertEqual(TierState(32, 16, 0, 0, write_reserved=b.write_reserved).free, 0)
        slots[0] += 4
        self.assertTrue(c.allow("b", 0, s))
        self.assertEqual(slots[0], 20)
        c.admitted("b", 0, s)
        self.assertEqual(slots[0], 24)
        self.assertEqual(b.write_reserved, 24)
        c.release("a", b)
        self.assertEqual(b.write_reserved, 8)
        c.release("b", b)
        self.assertEqual(b.write_reserved, 0)

    def test_change_pages_only_after_release(self):
        old = RequestState("a", 7, 0, 1, host=6, phase="releasing")
        log = Recorder()
        b = Obj(sample=lambda rows, t: (rows, None, None, None),
                observe=lambda row: replace(row, host=2, gpu=1))
        s = Scheduler([old], b, None, log, 1, 16)
        self.assertRaises(ValueError, s.resume_turn, "a", 4, 1, pages=3, now=8)
        s.released("a", 9)
        s.resume_turn("a", 4, 1, pages=3, now=10)
        r = s.rows["a"]
        self.assertEqual((r.phase, r.turn, r.due, r.pages, r.covered), ("waiting", 1, 4, 3, 2))
        self.assertEqual((log.rows[-1]["at"], log.rows[-1]["covered"]), (10, 2))

    def test_pin_pressure_cannot_hide_first_turn_arrivals(self):
        chain_state = object.__new__(Chain)
        chain_state.sessions = {"a": dict(inputs=[[1]*128, [2]*192], targets=[2])}
        chain_state.window = 8
        for turn in (0, 1):
            b = Obj(write_reserved=0)
            s = Obj(backend=b, capacity=Obj(request=Mock(return_value=False)))
            self.assertFalse(chain_state.allow("a", turn, s))
            self.assertEqual(b.write_reserved, 0)
            s.capacity.request.assert_called_once_with("a", turn, 2 - turn, "write", commit=False, allowed=True)

    def test_prefill_allocation_consumes_reserved_growth_before_release(self):
        c = object.__new__(Chain)
        c.writing = {"a": (4, [0] * 512)}
        node = Obj(component_data=[Obj(host_value=object())], write_through_pending_id=7)
        b = Obj(write_reserved=4, path=lambda k, key: [(0, 4, node), (4, 7, node)])
        c.sessions = {"a": {"inputs": [[0] * 512]}}
        c.reconcile(b)
        self.assertEqual(b.write_reserved, 1)
        c.reconcile(b)
        self.assertEqual(b.write_reserved, 1)
        c.release("a", b)
        self.assertEqual(b.write_reserved, 0)

    def test_idle_between_calls_does_not_close_owner(self):
        runner = object.__new__(owner.Owner)
        runner.group = {"turns": 6}
        runner.state = Obj(rows={"a": RequestState("a", 2, 10, 4, turn=1, phase="idle")})
        self.assertFalse(runner.complete())
        runner.state.rows["a"] = replace(runner.state.rows["a"], turn=6)
        self.assertTrue(runner.complete())

    @unittest.skipUnless(os.getenv("UNIFIED_TEST_SGLANG"), "requires prepared pinned SGLang")
    def test_write_preview_never_evicts_target_ready_or_locked_prefix(self):
        from unified.backends.sglang.host_check import fixture, seed, transfer, drain
        sessions = chain("cal", 3, "tight")["sessions"]
        rows = {r["key"]: RequestState(r["key"], r["pages"], 0, 1, host=r["pages"]) for r in sessions}
        a, b, c = rows
        rows[c] = replace(rows[c], due=100)
        with tempfile.TemporaryDirectory() as tmp:
            dev, pool, store = fixture(64, tmp, sessions)
            try:
                seed(dev, pool, store)
                for k, row in rows.items():
                    transfer(dev, k, 0, row.pages)
                free = pool.available_size() // dev.page
                s = Scheduler(tuple(rows.values()), dev, None, Recorder(), 1, 16)
                s.plan = Plan(1, tuple(rows), {c: rows[c].pages, a: 0, b: 0}, tuple(rows), (), {})
                s.pins.apply(s.plan)
                lock = dev.pin(c, rows[c].pages)
                self.assertFalse(s.capacity.request(a, 0, free + 1, "write", commit=False))
                dev.unpin(lock)
                s.sample()
                self.assertTrue(s.capacity.request(a, 0, free + 1, "write", commit=False))
                self.assertEqual(pool.available_size(), free * dev.page)
                self.assertTrue(s.capacity.request(a, 0, free + 1, "write"))
                self.assertEqual(dev.observe(rows[c]).host, rows[c].pages - 1)
                self.assertEqual(s.pins.holds[c][0].count, rows[c].pages - 1)
                s.pins.drop(c, "test")
                for k in (a, b):
                    self.assertTrue(dev.observe(rows[k]).ready)
                drain(dev)
            finally:
                dev.close()
                store.close()

    @unittest.skipUnless(os.getenv("UNIFIED_TEST_SGLANG"), "requires prepared pinned SGLang")
    def test_spare_suffix_is_not_counted_twice_or_removed_whole(self):
        from unified.backends.sglang.host_check import fixture, seed, transfer, drain
        sessions = chain("cal", 2, "tight")["sessions"]
        r, other = sessions
        k = r["key"]
        with tempfile.TemporaryDirectory() as tmp:
            b, pool, store = fixture(48, tmp, sessions)
            try:
                seed(b, pool, store)
                transfer(b, k, 0, r["pages"])
                full = b.keys[k]
                b.set_prefix(k, full[:128])
                rows = [RequestState(k, 2, 100, 1), RequestState(other["key"], other["pages"], 50, 1)]
                s = Scheduler(rows, b, None, Recorder(), 1, 16)
                self.assertEqual(s.snapshot().spare_pages, r["pages"] - 2)
                self.assertTrue(s.capacity.request(other["key"], 0, b.host_free() + 1, "write"))
                s.sample()
                self.assertEqual(s.snapshot().spare_pages, r["pages"] - 3)
                self.assertTrue(s.rows[k].ready)
                b.set_prefix(k, full)
                self.assertEqual(b.observe(RequestState(k, r["pages"], 10, 1)).host, r["pages"] - 1)
                drain(b)
            finally:
                b.close()
                store.close()

    @unittest.skipUnless(os.getenv("UNIFIED_TEST_SGLANG"), "requires prepared pinned SGLang")
    def test_shrink_at_interior_and_restore_full(self):
        from unified.backends.sglang.host_check import fixture, seed, transfer, drain
        sessions = chain("cal", 1, "tight")["sessions"]
        r = sessions[0]
        with tempfile.TemporaryDirectory() as tmp:
            b, pool, store = fixture(32, tmp, sessions)
            try:
                seed(b, pool, store)
                transfer(b, r["key"], 0, r["pages"])
                full = b.keys[r["key"]]
                b.set_prefix(r["key"], full[:128])
                observed = b.observe(RequestState(r["key"], 2, 0, 1))
                self.assertEqual(observed.host, 2)
                # Cannot evict a larger physical node to reclaim a short requested prefix.
                self.assertEqual(b.evict("host", r["key"], 2), 0)
                lock = b.pin(r["key"], 2)
                self.assertIsNotNone(lock)
                b.unpin(lock)
                b.set_prefix(r["key"], full)
                self.assertEqual(b.observe(RequestState(r["key"], r["pages"], 0, 1)).host, r["pages"])
                drain(b)
            finally:
                b.close()
                store.close()
