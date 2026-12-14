"""Offline dispatch check with real adapters and only the engine transport replaced."""
import unittest
from unittest.mock import patch

from p3b_scale import effective
from p3b_scale.demand import flight, pipelined, refill, verify_owner, window
from p3b_scale.demand.progress import controller
from gpu_replay import Engine, Wait, clock


class ProgressPoliciesTest(unittest.IsolatedAsyncioTestCase):
    async def test_real_adapter_keeps_fifo_single_and_acks_the_right_message(self):
        for policy in ("A", "TripleKV-Oracle", "CacheWise", "MDD-Base", "Ours"):
            with self.subTest(policy=policy):
                await self.check_adapter(policy)

    async def check_adapter(self, policy):
        events: list[dict] = []
        calls = []

        def emit(event, **terms):
            events.append(dict(event=event, at_us=clock(), **terms))

        async def transport(route, payload):
            self.assertEqual(route, "/v1/kv/control")
            kind = payload["kind"]
            calls.append(kind)
            if kind == "residency_batch":
                return dict(plan_id=payload["plan_id"])
            if kind == "ack":
                self.assertEqual(payload["message_id"], next(e.get("batch_message_id") or e["message_id"]
                                 for e in events if e["event"] == "action_submit"))
                return {}
            self.assertEqual(kind, "submit")
            env = payload["envelope"]
            action, = env["actions"]
            self.assertEqual(action["action_type"], "sglang.prefetch")
            target = action["payload"]["target"]
            self.assertEqual(target["cache_salt"], "cold")
            span = dict(status="completed", location=dict(tier="host"),
                        coverage=dict(component="full", start_token=0, end_token=len(target["token_ids"])))
            ref = dict(message_id=env["message_id"], action_id=action["action_id"], operation_id="native")
            return dict(results=[dict(ref=ref, update=dict(status="completed", quiescent=True),
                                      public_result=dict(ready_scope=[span]))])

        engine = Engine("", None, emit)
        engine.ctx = dict(namespace="test")
        engine.page, engine.capacity = 64, 8
        delta = 5_000_000
        ctl = controller(engine, policy, delta, 16, emit, native=None)
        fifo = policy in ("A", "TripleKV-Oracle", "CacheWise")
        self.assertIs(type(ctl), flight.Controller if fifo else pipelined.Controller)
        ctl.initial = (dict(cold=dict(gpu=[], host=[])), 8)
        due = clock() + 10_000_000
        ctl.wait(Wait("cold", [0] * 256, due, 30))
        with patch.object(engine, "request", transport), patch.object(window, "prefetch_one", refill.submit):
            await ctl.tick()
            await ctl.e.drain()
            await ctl.collect(drain=True)
        self.assertEqual(calls, [] if policy == "A" else ["residency_batch", "submit", "ack"])
        wave = dict(policy=policy, dispatch="demand-v4", flight_limit=4, page_us=delta)
        effective.check_lane(events, dict(wave, row=dict(policy=policy)))
        verify_owner.verify_windows(wave, events, {"cold": due}, 16)
        self.assertEqual(wave["peak_hints"], int(policy != "A"))
        stats = verify_owner.registry_acks(events, 4, native_fifo=fifo)
        self.assertEqual(stats.get("registry_ack_count"), None if fifo else 1)
