"""Exercise the real hint loop while only the registry acknowledgement stalls."""
import asyncio
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from p3b_scale.demand import pipelined, refill, verify_owner, window
from p3b_scale.demand.test_window import FakeEngine
from gpu_replay import Wait


class DelayedAck(FakeEngine):
    def __init__(self):
        super().__init__()
        self.sent = []
        self.acked = []
        self.failed = False
        self.fifth = asyncio.Event()

    async def control(self, kind, **kw):
        if kind == "ack":
            await self.finish.wait()
            if self.failed:
                raise ValueError("ack rejected")
            self.acked.append(kw["message_id"])
            return {}
        assert kind == "submit"
        env = kw["envelope"]
        self.sent.append(env["message_id"])
        if len(self.sent) == 5:
            self.fifth.set()
        ref = dict(message_id=env["message_id"], action_id="0", operation_id="native")
        span = dict(status="completed", coverage=dict(component="full", start_token=0, end_token=256),
                    location=dict(tier="host"))
        return dict(results=[dict(ref=ref, update=dict(status="completed", quiescent=True),
                                  public_result=dict(ready_scope=[span]))])


class PipelinedTest(unittest.IsolatedAsyncioTestCase):
    async def test_recorded_128_opening_does_not_lose_three_refill_opportunities(self):
        # 401bc150c4f0, Ours. Freeze the opening's first 11 cold jobs and the
        # first three terminal times. Extra submissions have no assumed result.
        opening = [(24, 4, 37511), (51, 4, 77792), (33, 4, 178678), (13, 4, 211778),
                   (42, 9, 358739), (57, 11, 368566), (17, 4, 427984), (28, 4, 502701),
                   (8, 5, 584500), (54, 4, 623975), (3, 4, 702806)]
        release = {i: asyncio.Event() for i, _, _ in opening}
        submitted = {i: asyncio.Event() for i in release}

        class Timed(DelayedAck):
            async def control(self, kind, **kw):
                if kind == "submit":
                    i = int(kw["envelope"]["actions"][0]["payload"]["target"]["cache_salt"])
                    submitted[i].set()
                    await release[i].wait()
                return await super().control(kind, **kw)

        engine = Timed()
        ctl = pipelined.Controller(engine, "Ours", 11336, 16, lambda *a, **kw: None)
        seen = [(Wait(str(i), [0] * (n * 64), due, 30), 0, 0) for i, n, due in opening]
        for w, _, _ in seen:
            ctl.wait(w)
        plan = NS(order=list(range(len(seen))), delay=[0] * len(seen))
        with patch.object(window, "clock", return_value=11707) as clock:
            run = asyncio.create_task(refill.submit(ctl, plan, None, seen,
                                                    [(n, 0, due, 30) for _, n, due in opening], 0))
            try:
                await asyncio.wait_for(submitted[13].wait(), 1)
                for sid, at, next_sid in [(24, 250624, 42), (51, 493752, 28), (33, 695182, 3)]:
                    clock.return_value = at
                    release[sid].set()
                    await asyncio.wait_for(submitted[next_sid].wait(), 1)
                    self.assertFalse(engine.acked)
                self.assertEqual([i for i, ev in submitted.items() if ev.is_set()], [24, 51, 33, 13, 42, 28, 3])
            finally:
                ctl.stop = True
                engine.finish.set()
                for event in release.values():
                    event.set()
                await run
                await ctl.collect(drain=True)

    async def test_fifth_can_run_while_four_quiescent_receipts_await_ack(self):
        for name in ("Ours", "MDD-Base"):
            engine = DelayedAck()
            events: list[dict] = []
            ctl = pipelined.Controller(engine, name, 1, 16,
                                       lambda event, **kw: events.append(dict(event=event, at_us=101 + len(events), **kw)))
            ctl.plan_id = 1
            seen = [(Wait(str(i), [0] * 256, 300, 30), 0, 0) for i in range(5)]
            for w, _, _ in seen:
                ctl.wait(w)
            plan = NS(order=list(range(5)), delay=[0] * 5)
            with patch.object(window, "clock", return_value=101):
                run = asyncio.create_task(refill.submit(ctl, plan, None, seen, [(4, 0, 200, 30)] * 5, 100))
                try:
                    for _ in range(30):
                        if engine.fifth.is_set():
                            break
                        await asyncio.sleep(0)
                    self.assertEqual(len(engine.sent), 5)
                    self.assertEqual(len(ctl.receipts.pending), 4)
                    self.assertFalse(engine.acked)
                finally:
                    engine.finish.set()
                    await run
                    await ctl.collect(drain=True)
                self.assertCountEqual(engine.sent, engine.acked)
                self.assertFalse(ctl.receipts.pending)
                self.assertEqual(verify_owner.registry_acks(events, 4),
                                 dict(peak_registry_acks=4, registry_ack_count=5, submits_during_ack=1))
                with self.assertRaisesRegex(ValueError, "Incomplete registry"):
                    verify_owner.registry_acks(events[:-1], 4)
                with self.assertRaisesRegex(ValueError, "Unexpected registry"):
                    verify_owner.registry_acks(events, 3)
                due = {w.sid: w.due for w, _, _ in seen}
                wave = dict(policy=name, dispatch="demand-v4", flight_limit=4, page_us=1)
                opening = dict(event="plan", plan_id=1, session_ids=list(due), snapshot_us=100,
                               jobs=[(4, 0, 200, 30)] * 5, order=plan.order, delay=plan.delay)
                alloc = dict(event="allocation_reply", plan_id=1, at_us=100)
                verify_owner.verify_windows(wave, [opening, alloc, *events], due, 16)
                end = next(e["at_us"] for e in events if e["event"] == "action_end")
                next_submit = [e["at_us"] for e in events if e["event"] == "action_submit"][4]
                self.assertEqual(wave["opening_refill_us"], next_submit - end)

    async def test_ack_error_stops_dispatch_and_cannot_pass_drain(self):
        engine = DelayedAck()
        ctl = pipelined.Controller(engine, "Ours", 1, 16, lambda *a, **kw: None)
        engine.failed = True
        await ctl.receipts.control("ack", message_id="bad")
        engine.finish.set()
        with self.assertRaisesRegex(RuntimeError, "Unsettled registry"):
            await ctl.collect(drain=True)
        self.assertTrue(ctl.stop and ctl.e.uncertain)
        self.assertFalse(ctl.receipts.pending)
        with self.assertRaisesRegex(RuntimeError, "Unsettled registry"):
            await ctl.receipts.control("submit")
        self.assertFalse(engine.sent)
