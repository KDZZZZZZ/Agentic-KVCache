"""CPU-only checks for the CacheWise HiCache adapter."""
from copy import deepcopy
import unittest

from p3b_scale.demand.cachewise import CacheWiseAdapter, CacheWiseController, verify_projections
from gpu_replay import Wait, clock
from test_p3b_active import Engine


class ProjectionTest(unittest.TestCase):
    def setUp(self):
        self.adapter = CacheWiseAdapter(10, 2)
        self.adapter.due.update(first=120, near=170, far=190)
        self.sids = ["first", "near", "far"]
        self.jobs = [(5, 2, 20, 1), (2, 2, 70, 1), (3, 3, 90, 1)]

    def test_pressure_preserves_nearer_prefix_and_drops_only_the_far_tail(self):
        projected = self.adapter.decide(self.sids, self.jobs, 0, 100)
        self.assertEqual(projected["target"], [0, 2])
        self.assertEqual(projected["dropped"], [[2, 2]])
        self.assertEqual(projected["priority"], [2, 2, 1])
        self.assertEqual(self.adapter.decide(self.sids, self.jobs, 1, 100)["dropped"], [[2, 1]])
        spare = self.adapter.decide(self.sids, self.jobs, 2, 100)
        self.assertEqual(spare["priority"], [0, 0, 0])
        self.assertEqual(spare["dropped"], [])

    def test_jit_and_original_session_index_tie(self):
        self.adapter.due.update(first=130, near=130)
        self.assertIsNone(self.adapter.decide(["first"], [(3, 0, 31, 0)], 4, 99)["target"])
        both = self.adapter.decide(["near", "first"], [(3, 0, 30, 0)] * 2, 4, 100)
        self.assertEqual(both["target"], [1, 2])
        self.assertIsNone(self.adapter.decide(["near"], [(3, 0, 30, 0)], 0, 100)["target"])

    def test_partial_read_keeps_admission_and_ignores_late_completion(self):
        self.adapter.decide(self.sids, self.jobs, 3, 100)
        self.adapter.started("first", 100)
        with self.assertRaises(ValueError):
            self.adapter.started("first", 101)
        self.adapter.done("near", 101)
        self.assertEqual(self.adapter.inflight, ("first", 100))
        self.adapter.done("first", 102)
        chunk = self.adapter.decide(["first"], [(5, 4, 18, 1)], 2, 102)
        self.assertEqual(chunk["target"], [0, 1])
        self.adapter.started("first", 103)
        self.adapter.arrive("first", 104)
        self.adapter.done("first", 105)
        self.assertFalse(self.adapter.adviser.rule.admitted)
        with self.assertRaises(ValueError):
            self.adapter.decide(["first"], [(5, 4, 15, 1)], 2, 105)

    def test_replay_and_corruption(self):
        events = [dict(event="tool_wait", sid=s, due_us=d) for s, d in self.adapter.due.items()]
        events.extend([
            dict(event="plan", at_us=100, policy="CacheWise", session_ids=self.sids, jobs=self.jobs, free=0,
                 projection=self.adapter.decide(self.sids, self.jobs, 0, 100)),
            dict(event="action_submit", at_us=101, kind="prefetch", sid="first"),
            dict(event="action_submit", at_us=102, kind="pin", details=dict(mode="acquire", priority=10)),
            dict(event="action_end", at_us=103, kind="prefetch", sid="first", update=dict(status="completed")),
            dict(event="plan", at_us=104, policy="CacheWise", session_ids=["first"], jobs=[(5, 4, 16, 1)],
                 free=1, projection=dict(priority=[0], target=[0, 1], snapshot_us=104, dropped=[])),
        ])
        self.assertEqual(verify_projections(events, 10, 2), 2)
        for index, key, value in [(3, "free", 2), (4, "sid", "near"), (5, "details", dict(mode="acquire", priority=20)),
                                  (6, "update", dict(status="missing")), (7, "jobs", [(5, 4, 15, 1)])]:
            changed = deepcopy(events)
            changed[index][key] = value
            with self.subTest(index=index), self.assertRaises(ValueError):
                verify_projections(changed, 10, 2)


class ControllerTest(unittest.IsolatedAsyncioTestCase):
    async def test_shared_controller_incremental_prefix_and_soft_priority(self):
        engine = Engine()
        engine.release.set()
        engine.capacity = 10
        ctl = CacheWiseController(engine, "CacheWise", 1_000_000, 2, lambda *a, **kw: None)
        now = clock()
        for sid, total, due in [("first", 6, 2), ("near", 2, 7), ("far", 3, 9)]:
            ctl.wait(Wait(sid, [1] * (total * 64), now + due * 1_000_000, 1))
        ctl.initial = ({"first": dict(gpu=[(0, 64)], host=[(0, 192)]),
                        "near": dict(gpu=[], host=[(0, 128)]),
                        "far": dict(gpu=[], host=[(0, 192)])}, 0)
        await ctl.tick()
        await ctl.pin_task
        self.assertEqual(engine.actions, [("prefetch", "first", 320, {})])
        self.assertEqual({s: p.end for s, p in ctl.held.items()}, {"first": 192, "near": 128, "far": 64})
        self.assertEqual({p.priority for p in ctl.held.values()}, {10})
        await ctl.close_claims()
        self.assertFalse(ctl.held)
