"""Concurrency regression for the shared HiCache action path."""
import asyncio
import unittest

from test_p3b_backend import FakeEngine
from gpu_replay import Wait, clock
from policies import Decision
from p3b_scale.backend import Controller


class GateEngine(FakeEngine):
    def __init__(self):
        super().__init__()
        self.pin_started = asyncio.Event()
        self.release_gate = asyncio.Event()
        self.fail_read = False

    async def action(self, kind, sid, ids, **options):
        await super().action(kind, sid, ids, **options)
        if options.get("mode") == "acquire":
            self.pin_started.set()
            await self.release_gate.wait()
        if kind == "prefetch" and self.fail_read:
            raise RuntimeError("read failed")
        return True


class Dispatch(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.e = GateEngine()
        self.ctl = Controller(self.e, "test", 10, 2, lambda *a, **kw: None)
        self.ctl.plugin = lambda *_: Decision((0, 1, 2), (1, 0, 0), (0, 0, 0))
        now = clock()
        for sid in ("first", "expired", "cold"):
            due = now - 1 if sid == "expired" else now + 10_000_000
            self.ctl.wait(Wait(sid, [1] * 64, due, 5))

    async def test_read_not_blocked_by_pin_and_late_acquire_released(self):
        tick = asyncio.create_task(self.ctl.tick())
        try:
            await asyncio.wait_for(self.e.pin_started.wait(), 2)
            await asyncio.sleep(0)
            reads = [sid for kind, sid, *_ in self.e.actions if kind == "prefetch"]
            self.assertEqual(reads, ["cold"])
            self.ctl.arrive("first")
        finally:
            self.e.release_gate.set()
            await tick
        pins = [opts for kind, _, _, opts in self.e.actions if kind == "pin"]
        self.assertEqual([p["mode"] for p in pins], ["acquire", "release"])
        self.assertEqual(pins[0]["claim_id"], pins[1]["claim_id"])
        self.assertFalse(self.ctl.claims)

    async def test_read_failure_drains_acquire_before_propagating(self):
        self.e.fail_read = True
        tick = asyncio.create_task(self.ctl.tick())
        try:
            await asyncio.wait_for(self.e.pin_started.wait(), 2)
            await asyncio.sleep(0)
            self.assertFalse(tick.done())
        finally:
            self.e.release_gate.set()
            with self.assertRaisesRegex(RuntimeError, "read failed"):
                await tick
        self.assertIn("first", self.ctl.claims)
        self.assertEqual(self.ctl.pending["cold"].tries, 1)

    async def test_no_early_read_when_delayed(self):
        self.ctl.plugin = lambda *_: Decision((2, 1, 0), (1, 0, 0), (0, 0, 5_000_000))
        self.e.release_gate.set()
        await self.ctl.tick()
        self.assertEqual([(kind, sid) for kind, sid, *_ in self.e.actions], [("pin", "first")])
