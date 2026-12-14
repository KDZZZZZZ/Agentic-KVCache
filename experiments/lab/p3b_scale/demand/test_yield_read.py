import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock

from p3b_scale.demand import check_global
from p3b_scale.demand.check_fit import audit_fit
from p3b_scale.demand.yield_read import pack, project


class ConditionalTest(unittest.TestCase):
    def setUp(self):
        # The first operation is a 3-page hint due in 20us, behind it two demands.
        self.jobs = [(7, 4, 20, 0), (4, 0, 0, 0), (5, 0, 0, 0)]
        self.order = [0, 2, 1]
        self.flags = [False, True, True]

    def trial(self, flags=None, pages=5):
        return project(self.order, self.jobs, self.flags if flags is None else flags, 10, pages)

    def test_late_head_and_enough_space_yields_to_first_planned_demand(self):
        self.assertEqual(self.trial(), [2, 0, 1])
        self.assertEqual(self.order, [0, 2, 1])

    def test_capacity_and_aggregate_cost_guard(self):
        self.assertEqual(self.trial(pages=4), self.order)
        self.assertEqual(self.trial([False, False, True]), self.order)
        self.assertEqual(self.trial([False] * 3), self.order)
        self.assertEqual(self.trial([True] * 3), self.order)

    def test_on_time_hints_stay_in_front_including_tie(self):
        self.jobs[0] = (7, 4, 30, 0)
        self.assertEqual(self.trial(), self.order)

    def test_pack_only_reorders_known_ready_slots_and_ages_waiters(self):
        owner = NS(previous=dict(a=True, b=None, c=True), emit=Mock())
        queue = [NS(rid="a", output_ids=[], size=192), NS(rid="b", output_ids=[], size=1),
                 NS(rid="c", output_ids=[], size=128)]
        packed = pack(owner, queue, 64, lambda r: r.size)
        self.assertEqual([r.rid for r in packed], ["c", "b", "a"])
        self.assertEqual([r.rid for r in queue], ["a", "b", "c"])
        owner.previous["c"] = False
        self.assertEqual(pack(owner, queue, 64, lambda r: r.size), queue)
        owner.previous["c"] = True
        self.assertEqual(pack(owner, queue, 64, lambda r: r.size), queue)

    def test_auditor_replays_read_exception_without_changing_plan(self):
        sids = ["hint", "first", "second"]
        decision = NS(order=self.order, keep=[4, 0, 0])
        whole = dict(sids=sids, jobs=self.jobs, initial=sids, demand=self.flags, yielded=True,
                     order=self.order, keep=decision.keep)
        rank = dict(global_plan=whole, sids=sids, ids=[5, 6, 7], policy="Ours", delta=10, elapsed_ns=0,
                    residual_only=[], jobs=self.jobs, free=5, pool=9, capacity=9, keep=decision.keep,
                    order=[2, 0, 1], ordered_sids=["second", "hint", "first"])
        check_global.replay(rank, "Ours", 10, Mock(return_value=decision))
        whole["yielded"] = False
        with self.assertRaisesRegex(ValueError, "yield drift"):
            check_global.replay(rank, "Ours", 10, Mock(return_value=decision))

    def test_pack_trace_cannot_move_an_unready_session(self):
        def emit(kind, **fields):
            return dict(event="p3b_" + kind, pid=1, at_ns=2000, **fields)

        events = [emit("dispatch_ready"), emit("enqueue", rid="a"), emit("enqueue", rid="b"),
                  emit("fit_scan", changes=[["a", True], ["b", True]], full=False, queued=2, ready=2),
                  emit("fit_pack", rids=["a", "b"], ages=[0, 0], tokens=[400, 200], order=[1, 0]),
                  emit("admit", rid="b"), emit("admit", rid="a")]
        costs = {"a": 400, "b": 200}
        self.assertEqual(audit_fit(events, 1, set(costs), coordinated=True, footprints=costs)["fit_pack_changes"], 1)
        events[3].update(changes=[["a", True], ["b", False]], ready=1)
        with self.assertRaisesRegex(ValueError, "ready set"):
            audit_fit(events, 1, set(costs), coordinated=True, footprints=costs)
