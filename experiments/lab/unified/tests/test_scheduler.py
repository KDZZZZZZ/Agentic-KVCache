import unittest
from types import SimpleNamespace as Obj
from unittest.mock import patch
from unified.audit.parity import parity
from unified.backends.simulator import Simulator
from unified.core.state import RequestState
from unified.core.events import Recorder
from unified.core.plan import Plan
from unified.executor.scheduler import Scheduler
from unified.executor.replay import replay
from unified.executor.read_queue import ReadQueue


class Reverse:
    def decide(self, s):
        ids = tuple(r.key for r in reversed(s.pending))
        return Plan(s.version, ids, dict.fromkeys(ids, 0), ids, ids, dict.fromkeys(ids, 0))


class Lifecycle(unittest.TestCase):
    def setUp(self):
        rows = [RequestState(k, 4, 2 + i, 15) for i, k in enumerate("abcde")]
        self.b, self.log = Simulator(rows, 10, 4, 2, 3), Recorder()
        self.s = Scheduler(rows, self.b, Reverse(), self.log, 2, 4)

    def test_order_replan_and_promotion(self):
        self.s.tick(0)
        self.assertEqual(self.s.queue.ticket.key, "c")
        self.s.tick(2)
        self.assertEqual(self.s.version, 2)
        self.s.tick(4)
        for kind in ("publish", "promote"):
            self.assertEqual(sum(e["kind"] == kind for e in self.log.rows), 1)
        self.assertEqual(parity(self.log.rows, Reverse()), 3)

    def test_failed_reclaim_cannot_read_new_victim_from_old_plan(self):
        # cal256 issue 454. Seven idle pages and one suffix were reclaimed,
        # but a native lock prevented satisfying the 16-page target.
        rows = [RequestState("x", 7, 0, 1, phase="idle"), RequestState("y", 8, 0, 1, phase="idle"),
                RequestState("b", 4, 30, 1), RequestState("a", 16, 20, 1)]
        for failure in ("partial", "anchor"):
            b = Simulator(rows, 19, 16, 2)
            b.copies = dict(host=dict(x=7, y=8, b=4, a=0), gpu=dict.fromkeys("xyba", 0))
            original_evict, original_reserve = b.evict, b.reserve

            def evict(tier, key, n):
                if failure == "partial" and key == "y":
                    return 0
                return original_evict(tier, key, min(n, 1) if key == "b" else n)

            def reserve(ticket):
                return None if ticket.key == "a" else original_reserve(ticket)

            log = Recorder()
            state = Scheduler(rows, b, Reverse(), log, 2, 16)
            with self.subTest(failure=failure), patch.object(b, "evict", evict), patch.object(b, "reserve", reserve):
                if failure == "partial":
                    # A physical result shorter than the verified cut now fails closed.
                    self.assertRaisesRegex(RuntimeError, "short physical reclaim", state.tick, 0)
                    self.assertFalse(any(e["kind"] == "issue" for e in log.rows))
                    continue
                state.tick(0)
                self.assertEqual(state.rows["b"].host, 3)
                self.assertFalse(any(e["kind"] == "issue" and e["version"] == 1 for e in log.rows))
                state.tick(1)
                self.assertGreaterEqual(parity(log.rows, Reverse()), 2)

    def test_gpu_loss_creates_miss(self):
        self.s.tick(0)
        self.b.evict("gpu", "e", 4)
        self.b.evict("host", "e", 4)
        self.s.tick(1)
        self.assertTrue(any(e["kind"] == "new_miss" and e["key"] == "e" for e in self.log.rows))
        self.assertIn("gpu_loss", [e for e in self.log.rows if e["kind"] == "decision"][-1]["reasons"])

    def test_rounds_and_delayed_release(self):
        replay(self.s, 4)
        self.assertGreater(parity(self.log.rows, Reverse()), 4)
        for kind in ("admit", "released", "return"):
            self.assertEqual(sum(e["kind"] == kind for e in self.log.rows), 20)
        self.assertFalse(self.b.allocation or self.b.pins)
        self.assertTrue(any(e["snapshot"]["host"][5] for e in self.log.rows if e["kind"] == "decision"))

    def test_failed_submit_stale_turn(self):
        freed, log = [], []
        b = Obj(reserve=lambda _: 1, start=lambda *a: 1/0, cancel=freed.append,
                done=lambda now: True, finish=lambda t, live: live)
        q = ReadQueue(b, lambda kind, **kw: log.append(kind))
        row = RequestState("k", 3, 1, 2)
        self.assertRaises(ZeroDivisionError, q.start, row, 3, 0, 1)
        self.assertEqual(freed, [1])
        b.start = lambda *a: None
        q.start(row, 3, 0, 2)
        self.assertRaises(ValueError, q.start, row, 3, 0, 3)
        q.poll({"k": RequestState("k", 3, 1, 2, turn=1)}, 4)
        self.assertEqual(log[-1], "discard")
