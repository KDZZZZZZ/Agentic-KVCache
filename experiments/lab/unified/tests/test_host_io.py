"""P3a host I/O contract without SGLang, torch or a filesystem worker."""
import unittest
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

from unified.backends.sglang.host_io import HostPhysical
from unified.backends.sglang.physical import Physical, Slots
from unified.core.state import Read


class Key(tuple):
    @property
    def token_ids(self):
        return self


class HostIO(unittest.TestCase):
    def setUp(self):
        with patch.object(Physical, "__init__", return_value=None):
            b = self.b = HostPhysical(None, [], 7)
        b.pending = None
        b.page, b.write_reserved = 2, 0
        b.keys, b.hashes = {"a": Key(), "b": Key([5, 6])}, {"a": [], "b": ["b0"]}
        b.prefix = lambda key, tokens: Key(tokens)

        def update(key, prefix):
            b.keys[key] = prefix
            b.hashes[key] = [f"{key}{i}" for i in range(len(prefix) // b.page)]

        b.set_prefix, b.anchor = update, Mock(return_value=Obj(id=9))
        b.worker, b.controller, b.tree, b.cache, b.pool = (Mock() for _ in range(5))
        b.pool.available_size.return_value = 12
        b.pool.alloc.side_effect = lambda n: list(range(10, 10 + n))
        b.tree.insert_host.return_value = Obj(cache_actions=[], prefix_len=0, host_insert_dropped=False)
        b.controller.storage_backend.set.return_value = True
        self.ticket = Read(1, "b", 0, 1, False, 0, 0)
        self.future = b.worker.submit.return_value
        self.future.result.return_value = (101, 105)
        self.enterContext(patch.dict("sys.modules", {"torch": Obj(int16="int16")}))

    def test_read_waits_only_at_deadline_and_records_real_time(self):
        b = self.b
        b.set_prefix("b", Key([5, 6, 7, 8]))
        ticket = Read(1, "b", 0, 2, False, 0, 0)
        b.start(ticket, Slots([0, 1, 2, 3], 9, None), 10)
        self.assertEqual(b.deadline, 24)
        self.assertFalse(b.done(23))
        self.assertRaises(RuntimeError, b.finish, ticket, True)
        self.future.result.assert_not_called()
        b.tree.insert_host.assert_not_called()
        self.assertTrue(b.done(24))
        self.future.result.assert_called_once_with(timeout=30)
        self.assertTrue(b.finish(ticket, True))
        self.assertEqual(b.last_io, (101, 105))
        self.assertIsNone(b.deadline)
        self.assertFalse(b.done(25))

    def test_timeout_does_not_publish_or_recycle_active_slots(self):
        b = self.b
        self.future.result.side_effect = TimeoutError
        b.start(self.ticket, Slots([0, 1], 9, None), 1)
        self.assertRaises(TimeoutError, b.done, 8)
        b.tree.insert_host.assert_not_called()
        b.pool.free.assert_not_called()
        b.close()
        b.pool.free.assert_called_once_with([0, 1])

    def test_grow_trim_and_regrow_during_unrelated_read(self):
        b = self.b
        b.start(self.ticket, Slots([0, 1], 9, None), 2)
        pending = b.pending
        b.write_prefix("a", [1, 2])
        event = b.write_prefix("a", [1, 2, 3, 4])
        self.assertEqual((event["start"], event["count"]), (1, 1))
        self.assertGreaterEqual(event["write_us"], 0)
        b.tree.insert_host.assert_called_with(9, (3, 4), [10, 11], ["a1"])
        pool = b.pool.anchor_entry.host_pool
        self.assertEqual(pool.set_from_flat_data_page.call_count, 2)
        data = pool.get_dummy_flat_data_page.return_value
        data.view.return_value.fill_.assert_called_with(2)
        b.controller.storage_backend.set.assert_called_with("a1", data)
        b.evict = Mock(return_value=1)
        self.assertEqual(b.write_prefix("a", [1, 2]), dict(start=2, count=0, write_us=0))
        b.evict.assert_called_once_with("host", "a", 1)
        self.assertEqual(b.hashes["a"], ["a0"])
        self.assertEqual(b.write_prefix("a", [1, 2]), dict(start=1, count=0, write_us=0))
        self.assertEqual(b.pool.alloc.call_count, 2)
        b.write_prefix("a", [1, 2, 3, 4])
        self.assertEqual(b.ids, {"a0": 1, "a1": 2})
        self.assertRaises(ValueError, b._marker, "a1", "b", 1)
        self.assertIs(b.pending, pending)
        self.assertEqual(b.deadline, 9)
        self.future.result.assert_not_called()

    def test_write_failure_frees_only_new_slots(self):
        b = self.b
        b.write_prefix("a", [1, 2])
        b.controller.storage_backend.set.return_value = False
        self.assertRaises(OSError, b.write_prefix, "a", [1, 2, 3, 4])
        self.assertEqual(b.hashes["a"], ["a0"])
        b.pool.free.assert_called_once_with([10, 11])
        self.assertEqual(b.tree.insert_host.call_count, 1)
        self.assertRaises(ValueError, b.write_prefix, "a", [1, 3])
        self.assertRaises(ValueError, b.write_prefix, "a", [1])

    def test_capacity_and_dropped_insert_are_hard_failures(self):
        b = self.b
        b.write_reserved = 5
        self.assertRaises(RuntimeError, b.write_prefix, "a", [1, 2, 3, 4])
        b.pool.alloc.assert_not_called()
        b.tree.insert_host.return_value.host_insert_dropped = True
        self.assertRaises(RuntimeError, b.write_prefix, "a", [1, 2])
        b.pool.free.assert_called_once_with([10, 11])
        self.assertEqual(b.hashes["a"], [])
