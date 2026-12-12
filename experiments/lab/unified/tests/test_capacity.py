import unittest
from unified.backends.simulator import Simulator
from unified.core.state import RequestState, Read
from unified.core.plan import Plan
from unified.executor.eviction import reclaim
from unified.executor.residency import Residency


class Capacity(unittest.TestCase):
    def test_pressure(self):
        rows = [RequestState(k, 4, 100, 2) for k in "abcd"]
        b = Simulator(rows, 12, 4, 2)
        ticket = Read(1, "a", 0, 4, False, 1, 0)
        self.assertIsNone(b.reserve(ticket))
        pins = Residency(b, lambda *a, **kw: None)
        pins.apply(Plan(1, tuple("abcd"), dict(a=0, b=1, c=2, d=0), tuple("dcba"), (), {}))
        rows = {r.key: r for r in b.sample(rows, None)[0]}
        log = []
        def emit(event, **kw):
            log.append((kw["key"], kw["count"]))
        self.assertFalse(reclaim(b, rows, "dcba", "host", "a", 6, 1, emit))
        self.assertTrue(reclaim(b, rows, "dcba", "host", "a", 4, 1, emit))
        self.assertEqual(log, [("c", 2), ("b", 2)])
        self.assertRaises(ValueError, b.evict, "host", "c", 1)
        self.assertEqual(b.reserve(ticket), 1)
        self.assertRaises(ValueError, b.reserve, ticket)
        b.cancel(1)
        self.assertRaises(ValueError, b.cancel, 1)
