"""Physical capacity projection and compatibility with historical decisions."""
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

from unified.core.state import RequestState, Reservation, Snapshot, TierState
from unified.policies.lab import LabPolicy, project


def snapshot(*rows, free=0, floors=(), reservations=()):
    host = sum(r.host for r in rows)
    gpu = sum(r.gpu for r in rows)
    return Snapshot(10, 2, rows, TierState(32, gpu, 0, 0),
                    TierState(host + free + 2, host, sum(r.host_locked for r in rows), 0,
                              write_reserved=2),
                    TierState(64, 64, 0, 0), 3, 16, reservations=reservations, host_floors=floors)


class Projection(unittest.TestCase):
    def test_old_snapshot_keeps_original_problem_and_order(self):
        old = snapshot(RequestState("a", 10, 15, 8, host=4, gpu=1, host_locked=2),
                       RequestState("b", 4, 8, 8, host=4, gpu=4), floors=None)
        data = old.encode()
        data.pop("host_floors", None)
        s = Snapshot.decode(data)
        self.assertEqual(project(s)[1:], ([(9, 3, 5, 8)], 9))
        plan = LabPolicy("MDD-Base").decide(s)
        self.assertEqual(plan.read_order, ("a", "b"))
        self.assertEqual(plan.prefetch, plan.read_order)

    def test_residual_uses_native_floor_not_releasable_policy_pin(self):
        s = snapshot(RequestState("a", 7, 15, 8, host=5, gpu=1, host_locked=4),
                     RequestState("b", 6, 8, 8, host=2, gpu=4),
                     RequestState("idle", 6, 0, 8, host=5, gpu=2, phase="idle"),
                     RequestState("busy", 6, 0, 8, host=6, phase="active"),
                     free=1, floors=(("a", 2), ("idle", 4)),
                     reservations=(Reservation("a", 4, 1, "retention"),))
        # 1 free + 3 optional pages of a + 1 reclaimable idle page.
        jobs = ((5, 3, 5, 8), (2, 0, 0, 8))
        self.assertEqual(s, Snapshot.decode(s.encode()))
        policy = LabPolicy("custom")
        policy.plugin = Mock()
        policy.plugin.decide.return_value = SimpleNamespace(order=(1, 0), keep=(1, 0), delay=(2, 1))
        plan = policy.decide(s)
        plan.validate(s)
        policy.plugin.decide.assert_called_once_with(jobs, 5, 3)
        self.assertEqual(plan.read_order, ("b", "a"))
        self.assertEqual(plan.retention, {"a": 3, "b": 0})
        self.assertEqual(plan.delays, {"a": 2, "b": 1})
        self.assertEqual(LabPolicy("MDD-Base").decide(s).retention, {"a": 0, "b": 0})

    def test_oversize_does_not_inflate_capacity_or_hide_feasible_work(self):
        s = snapshot(RequestState("future", 8, 30, 5, host=1),
                     RequestState("due", 8, 2, 5, host=1),
                     RequestState("fits", 3, 12, 5),
                     RequestState("busy", 5, 0, 5, host=5, phase="active"), free=1)
        self.assertEqual(project(s)[1:], ([(3, 0, 2, 5)], 3))
        released = replace(s, version=3, requests=(*s.requests[:-1], replace(s.requests[-1], phase="idle")))
        for method in ("Ours", "MDD-Base"):
            policy = LabPolicy(method)
            plan = policy.decide(s)
            plan.validate(s)
            self.assertEqual(plan.read_order, ("fits", "due", "future"))
            self.assertEqual(plan.prefetch, ("fits",))
            next_plan = policy.decide(released)
            next_plan.validate(released)
            self.assertCountEqual(next_plan.prefetch, ("fits", "due", "future"))

    def test_no_capacity_preserves_ready_hold_without_creating_new_ones(self):
        s = snapshot(RequestState("held", 5, 8, 5, host=5, host_locked=3),
                     RequestState("ready", 4, 9, 5, host=4),
                     RequestState("miss", 6, 3, 5),
                     floors=(("held", 5), ("ready", 4)),
                     reservations=(Reservation("held", 3, 1, "retention"),))
        self.assertEqual(project(s), ([], [], 0))
        policy = LabPolicy("Ours")
        policy.plugin = Mock()
        plan = policy.decide(s)
        plan.validate(s)
        policy.plugin.decide.assert_not_called()
        self.assertEqual(plan.retention, {"held": 3, "ready": 0, "miss": 0})
        self.assertNotIn("miss", plan.prefetch)
