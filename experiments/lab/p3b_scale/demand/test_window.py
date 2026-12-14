"""Offline tests for native batched prefetch. No model or server required."""
import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from p3b_scale import active, backend, effective
from p3b_scale.demand import window
from gpu_replay import Wait


class FakeEngine:
    page = 64

    def __init__(self):
        self.calls: list[str] = []
        self.cancelled: list = []
        self.mode = "complete"
        self.start = asyncio.Event()
        self.finish = asyncio.Event()

    def target(self, sid, ids):
        return dict(cache_salt=sid, token_ids=ids)

    async def control(self, kind, **kw):
        self.calls.append(kind)
        if kind == "submit":
            self.envelope = kw["envelope"]
            self.start.set()
            if self.mode == "hold":
                await self.finish.wait()
        elif kw["message_id"] != self.envelope["message_id"]:
            raise AssertionError("wrong message")
        if kind == "ack":
            return {}
        if kind == "query" and self.mode == "timeout":
            raise TimeoutError("poll stalled")
        results = []
        for a in reversed(self.envelope["actions"]):
            key = a["action_id"]
            ref = dict(context=dict(namespace="x"), message_id=self.envelope["message_id"],
                       action_id=key, operation_id="op-" + key)
            status = "completed"
            if key == "0" and kind == "submit":
                status = "queued"  # quiescent, but not terminal
            if key == "1" and self.mode == "fail":
                status = "missing"
            if key == "0" and self.mode == "changed" and kind == "query":
                ref["operation_id"] = "different"
            results.append(dict(ref=ref, update=dict(status=status, quiescent=True)))
        if self.mode == "duplicate":
            results.append(results[0])
        return dict(results=results)

    async def request(self, route, data):
        if route != "/v1/kv/control" or set(data) != {"kind", "ref"} or data["kind"] != "cancel":
            raise AssertionError("unexpected cancellation")
        self.cancelled.append(data["ref"]["action_id"])


class WindowTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.engine = FakeEngine()
        self.events: list[dict] = []

        def emit(event, **data):
            self.events.append(dict(event=event, at_us=110, **data))

        self.ctl = active.Controller(self.engine, "Ours", 10, 2, emit)
        self.ctl.plan_id = 7
        self.seen = [(Wait(str(i), [i] * 320, due, 20), 1, 2)
                     for i, due in enumerate((115, 131, 145, 170, 210, 240, 250))]
        for w, _, _ in self.seen:
            self.ctl.wait(w)
        self.jobs = [(4, 1, w.due - 100, 20) for w, _, _ in self.seen]
        self.plan = SimpleNamespace(order=[0, 1, 2, 3, 5, 4, 6], delay=[0] * 7)
        self.events.append(dict(event="plan", plan_id=7, at_us=100, order=self.plan.order,
                                keep=[0] * 7, jobs=self.jobs, session_ids=[w.sid for w, _, _ in self.seen]))
        clock = patch.object(window, "clock", return_value=110)
        clock.start()
        self.addCleanup(clock.stop)

    async def send(self, projection=None):
        await window.prefetch_one(self.ctl, self.plan, projection, self.seen, self.jobs, 100)

    async def test_rolling_estimate_and_native_receipts(self):
        await self.send()
        event = self.events[1]
        self.assertEqual(event["selected"], [1, 3, 5, 4])
        self.assertEqual(event["skipped_indices"], [0, 2])
        self.assertEqual(event["size"], 4)
        self.assertFalse(event["fallback"])
        self.assertEqual(self.engine.calls, ["submit", "query", "ack"])
        actions = self.engine.envelope["actions"]
        self.assertEqual([a["payload"]["target"]["cache_salt"] for a in actions], ["1", "3", "5", "4"])
        for action in actions:
            self.assertEqual(action["action_type"], "sglang.prefetch")
            self.assertEqual(len(action["payload"]["target"]["token_ids"]), 256)
            self.assertEqual(action["payload"]["timeout_ms"], 120_000)
        reqs = {w.sid: dict(actual_lcp_pages=5, due_us=w.due, sent_us=w.due) for w, _, _ in self.seen}
        rows = list(effective.action_rows(self.events, reqs, 100, 2))
        self.assertEqual(len(rows), 4)
        self.assertEqual(sum(w.tries for w, _, _ in self.seen), 4)
        self.assertTrue(all(x["submitted_extra_pages"] == 2 for x in rows))

    async def test_gate_retry_identity_and_fallback(self):
        for w, _, _ in self.seen:
            w.due = 112
        self.ctl.arrive("0")
        self.seen[1][0].retry_at = 111
        self.seen[2][0].attempted = (256, 1, 1)
        self.seen[2][0].tries = 3
        self.plan.delay[3] = 1011
        self.seen[5][0].attempted = (128, 0, 0)
        self.seen[5][0].tries = 3
        await self.send()
        self.assertTrue(self.events[1]["fallback"])
        self.assertEqual(self.events[1]["selected"], [5])
        self.assertEqual(self.events[1]["skipped"], 2)
        self.assertEqual(self.seen[5][0].tries, 1)
        self.assertEqual(self.seen[5][0].retry_at, 20110)
        self.ctl.pending.clear()
        await self.send()
        self.assertEqual(self.engine.calls.count("submit"), 1)

    async def test_fifo_adapters_bypass_window(self):
        with patch.object(backend.Controller, "prefetch_one", return_value=None) as single:
            await self.send({"target": [0, 1]})
            single.assert_awaited_once()
        self.assertEqual(self.engine.calls, [])

    async def test_terminal_miss_and_reordered_replies(self):
        self.engine.mode = "fail"
        await self.send()
        self.assertEqual(self.ctl.errors, 1)
        self.assertFalse(self.ctl.e.uncertain)
        self.assertEqual(self.engine.calls[-1], "ack")
        completed = [e for e in self.events if e["event"] == "action_end"]
        self.assertEqual([e["action_id"] for e in completed], ["3", "2", "1", "0"])
        self.assertEqual(len({e["message_id"] for e in completed}), 4)

    async def test_timeout_cancels_only_pending_and_stops(self):
        self.engine.mode = "timeout"
        with self.assertRaises(TimeoutError):
            await self.send()
        self.assertTrue(self.ctl.stop and self.ctl.e.uncertain)
        self.assertEqual(self.events[-1]["event"], "control_timeout")
        self.assertEqual(self.engine.cancelled, ["0"])
        with self.assertRaises(RuntimeError):
            await self.send()
        self.assertEqual(self.engine.calls, ["submit", "query"])

    async def test_malformed_envelope(self):
        self.engine.mode = "duplicate"
        with self.assertRaisesRegex(ValueError, "duplicate"):
            await self.send()
        self.assertTrue(self.ctl.e.uncertain)
        self.assertNotIn("ack", self.engine.calls)

    async def test_reference_drift(self):
        self.engine.mode = "changed"
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            await self.send()
        self.assertEqual(self.engine.cancelled, ["0"])

    async def test_no_cross_window_overlap(self):
        self.engine.mode = "hold"
        task = asyncio.create_task(self.send())
        await asyncio.wait_for(self.engine.start.wait(), timeout=1)
        with self.assertRaises(RuntimeError):
            await self.send()
        self.engine.finish.set()
        await task
        self.assertEqual(self.engine.calls, ["submit", "query", "ack"])
