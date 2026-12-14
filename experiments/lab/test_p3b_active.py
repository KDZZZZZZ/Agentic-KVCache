"""Regression checks for one owner snapshot and nonblocking claim batches."""
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from test_p3b_backend import FakeEngine
from gpu_replay import Wait, clock, Engine as NativeEngine
from policies import Decision
from p3b_scale import active, runner


class Engine(FakeEngine):
    def __init__(self):
        super().__init__()
        self.release = asyncio.Event()
        self.sent = asyncio.Event()
        self.controls = []
        self.busy = []

    async def coverage(self, sid, ids):
        raise AssertionError("Timed observation cannot poll individual sessions")

    async def control(self, kind, **data):
        self.controls.append((kind, data))
        if kind == "residency_batch":
            group = {s: dict(gpu=[], host=[] if s.startswith("cold") else [[0, 64]])
                     for s in data["sids"] if s not in self.busy}
            return dict(coverage=group, unavailable=self.busy, host_free_tokens=256, owner_us=10)
        if kind == "submit":
            self.sent.set()
            await self.release.wait()
            return dict(results=[dict(ref=dict(action_id=a["action_id"]),
                                      update=dict(status="completed", quiescent=True))
                                 for a in data["envelope"]["actions"]])
        self.check_ack(kind)

    @staticmethod
    def check_ack(kind):
        if kind != "ack":
            raise AssertionError(kind)

    def target(self, sid, ids):
        return dict(cache_salt=sid, token_ids=ids)


class BatchControl(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.e = Engine()
        self.events: list[tuple] = []
        self.ctl = active.Controller(self.e, "test", 1000, 16,
                                     lambda k, **kw: self.events.append((k, kw)))
        self.ctl.plugin = lambda jobs, *_: Decision(tuple(range(len(jobs))),
                                                     tuple(j[1] for j in jobs), (0,) * len(jobs))
        for sid in ("hot1", "hot2", "cold1", "cold2"):
            self.ctl.wait(Wait(sid, [1] * 64, clock() + 10_000_000, 100))

    async def asyncTearDown(self):
        self.e.release.set()
        await self.ctl.close_claims()

    async def test_registry_ack_outside_read_lane(self):
        class NativeRead(Engine):
            action = NativeEngine.action

            async def control(self, kind, **data):
                if kind == "submit":
                    return dict(results=[dict(update=dict(status="completed", quiescent=True))])
                if kind == "ack":
                    self.sent.set()
                    await self.release.wait()
                    return {}
                return await super().control(kind, **data)

        engine = NativeRead()
        engine.emit = self.ctl.emit
        lane = active.ReadLane(self.ctl, engine)
        lane.starts["cold1"] = 0
        self.assertTrue(await asyncio.wait_for(lane.action("prefetch", "cold1", [1] * 64), 2))
        await asyncio.wait_for(engine.sent.wait(), 2)
        self.assertFalse(lane.ack.done())
        response = await lane.control("residency_batch", sids=["cold1"])
        self.assertIn("cold1", response["coverage"])
        engine.release.set()
        await lane.drain()
        self.assertIsNone(lane.ack)

    def test_wrong_calibration_is_rejected(self):
        profile = runner.HERE / "calibration/short8.json"
        data = json.loads(profile.read_text())
        cfg = runner.parameters(profile, data["source"], data["model_sha256"])
        self.assertEqual(cfg["service_us_by_bucket"], data["service_us_by_bucket"])
        with self.assertRaises(ValueError):
            runner.parameters(profile, weights={"config.json": "other"})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "wrong.json"
            for field, value in (("calibration_run", "test1"), ("batch", 32), ("output_tokens", 128)):
                path.write_text(json.dumps({**data, field: value}))
                with self.assertRaises(ValueError):
                    runner.parameters(path)

    async def test_demand_waits_for_same_transfer_without_disabling_the_timeout(self):
        class ParkedRead(Engine):
            action = NativeEngine.action
            queried = 0

            async def control(self, kind, **data):
                self.controls.append((kind, data))
                if kind == "ack":
                    return {}
                self.queried += int(kind == "query")
                done = self.queried == 2
                return dict(results=[dict(ref="x", update=dict(
                    status="completed" if done else "running", quiescent=done))])

            async def request(self, route, payload):
                self.controls.append((payload["kind"], payload))

        for demand, delay, success in [(False, 11, False), (True, 11, True), (True, 121, False)]:
            with self.subTest(demand=demand, delay=delay):
                engine = ParkedRead()
                engine.emit = self.ctl.emit
                lane = active.ReadLane(self.ctl, engine)
                lane.starts["cold1"] = 0
                if demand:
                    with patch.object(active, "ready", return_value=None):
                        await runner.demand_ready(engine, [], None, None)
                with patch("gpu_replay.clock", side_effect=[0, 0, delay * 1_000_000]):
                    self.assertEqual(await lane.action("prefetch", "cold1", [1] * 64), success)
                await lane.drain()
                self.assertEqual([k for k, _ in engine.controls],
                                 ["submit", "query", "query", "ack"] if success else ["submit", "query", "cancel"])
                self.assertEqual(lane.uncertain, not success)

    async def test_stop_issuing_after_unknown_read_outcome(self):
        class UncertainRead(Engine):
            async def action(self, kind, sid, ids):
                self.emit("control_timeout", sid=sid, kind=kind, message_id="x")
                return False

        engine = UncertainRead()
        engine.emit = self.ctl.emit
        lane = active.ReadLane(self.ctl, engine)
        lane.starts = {"cold1": 0, "cold2": 0}
        self.assertFalse(await lane.action("prefetch", "cold1", [1] * 64))
        self.assertTrue(self.ctl.stop)
        with self.assertRaises(RuntimeError):
            await lane.action("prefetch", "cold2", [1] * 64)
        self.assertEqual(sum(k == "read_intent" for k, _ in self.events), 1)

    async def test_new_read_before_slow_claim_ack(self):
        await asyncio.wait_for(self.ctl.tick(), 2)
        await asyncio.wait_for(self.e.sent.wait(), 2)
        self.ctl.arrive("cold1")
        self.ctl.arrive("hot1")
        await asyncio.wait_for(self.ctl.tick(), 2)
        self.assertEqual([s for k, s, *_ in self.e.actions if k == "prefetch"], ["cold1", "cold2"])
        self.assertEqual(sum(k == "residency_batch" for k, _ in self.e.controls), 2)
        self.assertEqual(sum(k == "submit" for k, _ in self.e.controls), 1)
        self.e.release.set()
        await self.ctl.close_claims()
        pins = [a["payload"] for k, v in self.e.controls if k == "submit" for a in v["envelope"]["actions"]]
        self.assertEqual(len(pins), 4)
        for pin in pins:
            if pin["mode"] == "acquire":
                self.assertGreater(pin["priority"], 0)
                self.assertNotIn("ttl_seconds", pin)
        self.assertCountEqual([a["claim_id"] for a in pins if a["mode"] == "acquire"],
                              [a["claim_id"] for a in pins if a["mode"] == "release"])
        self.assertEqual([v["plan_id"] for k, v in self.events if k == "read_intent"], [1, 2])

    async def test_do_not_invent_cold_state_during_transfers(self):
        self.e.busy = ["cold1"]
        await self.ctl.tick()
        plan, = [d for k, d in self.events if k == "plan"]
        self.assertNotIn("cold1", plan["session_ids"])
        self.assertEqual(self.e.actions[0][1], "cold2")
        self.assertIn("cold1", self.ctl.pending)

    async def test_reuse_only_after_all_pages_and_protections_are_settled(self):
        self.ctl.plugin = None
        self.ctl.name = "Ours"
        self.ctl.arrive("cold1")
        self.ctl.arrive("cold2")
        self.e.release.set()
        await self.ctl.tick()
        await self.ctl.pin_task
        await self.ctl.tick()
        self.assertEqual([k for k, _ in self.events if k in ("plan", "hot_reuse")], ["plan", "hot_reuse"])
        self.e.busy = ["hot2"]
        await self.ctl.tick()
        self.assertEqual(self.ctl.plan_id, 2)
        self.e.busy = []
        self.ctl.wait(Wait("cold3", [2] * 64, clock() + 1_000_000, 50))
        await self.ctl.tick()
        self.assertEqual(self.ctl.plan_id, 3)
        self.assertEqual(self.e.actions[0][:2], ("prefetch", "cold3"))

    async def test_native_and_delayed_decisions(self):
        self.ctl.plugin = lambda jobs, *_: Decision(tuple(range(len(jobs))), (0,) * len(jobs),
                                                     (10_000_000,) * len(jobs))
        await self.ctl.tick()
        self.ctl.name = "A"
        await self.ctl.tick()
        self.assertFalse(self.e.actions)
        self.assertTrue(all(k == "residency_batch" for k, _ in self.e.controls))
