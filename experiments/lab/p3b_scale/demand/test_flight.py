import asyncio
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from p3b_scale.demand import check_global, flight, flight_owner, refill, window
from p3b_scale.demand.test_check_global import fixture
from p3b_scale.demand.test_window import FakeEngine
from gpu_replay import Wait


class FlightTest(unittest.IsolatedAsyncioTestCase):
    async def test_refill_rechecks_arrivals_and_keeps_remaining_order(self):
        gates = {str(i): asyncio.Event() for i in range(7)}
        events = []

        async def blocked(ctl, msg, actions, waits):
            await gates[waits["0"].sid].wait()

        def emit(event, **fields):
            if event == "window_submit":
                events.append((fields["slot"], fields["selected"][0]))

        ctl = flight.Controller(FakeEngine(), "Ours", 1, 16, emit)
        seen = [(Wait(str(i), [0] * 256, 300, 30), 0, 0) for i in range(7)]
        for wait, _, _ in seen:
            ctl.wait(wait)
        plan = NS(order=list(range(7)), delay=[0] * 7)
        with patch.object(window, "_submit", blocked), patch.object(window, "clock", return_value=101):
            run = asyncio.create_task(refill.submit(ctl, plan, None, seen, [(4, 0, 200, 30)] * 7, 100))
            await asyncio.sleep(0)
            self.assertEqual(len(ctl.flights), 4)
            ctl.arrive("4")
            gates["2"].set()
            gates["1"].set()
            await asyncio.wait_for(run, 1)
            self.assertEqual(events, [(0, 0), (1, 1), (2, 2), (3, 3), (4, 5), (5, 6)])
            self.assertEqual(set(ctl.flights), {"0", "3", "5", "6"})
            for gate in gates.values():
                gate.set()
            await ctl.collect(drain=True)

    async def test_inflight_work_cannot_duplicate_or_block_other_slots(self):
        gates = {str(i): asyncio.Event() for i in range(7)}
        events = []

        async def blocked(ctl, msg, actions, waits):
            sid = waits["0"].sid
            await gates[sid].wait()

        def log(name, **kwargs):
            if name == "action_submit":
                events.append(kwargs["sid"])

        ctl = flight.Controller(FakeEngine(), "Ours", 1, 16, log)
        seen = [(Wait(str(i), [0] * 256, 400, 30), 0, 0) for i in range(7)]
        for wait, _, _ in seen:
            ctl.wait(wait)
        plan = NS(order=list(range(7)), delay=[0] * 7)
        jobs = [(4, 0, 300, 30) for _ in seen]
        args = (ctl, plan, None, seen, jobs, 100)
        with patch.object(window, "_submit", blocked), patch.object(window, "clock", return_value=101):
            await flight.submit(*args)
            self.assertEqual(events, ["0", "1", "2", "3"])
            gates["2"].set()
            await asyncio.sleep(0)
            await ctl.collect()
            ctl.arrive("2")
            self.assertEqual(len(ctl.flights), 3)
            await flight.submit(*args)
            self.assertEqual(events, ["0", "1", "2", "3", "4"])
            ctl.e.uncertain = True
            with self.assertRaises(RuntimeError):
                await flight.submit(*args)
            for gate in gates.values():
                gate.set()
            await ctl.collect(drain=True)
            self.assertFalse(ctl.flights)

    def test_mdd_keeps_initial_order_across_client_updates(self):
        ctl = NS(name="MDD-Base")
        plan = NS(order=[1, 0])
        seen = [(NS(sid="x"),), (NS(sid="y"),)]
        self.assertEqual(flight.permutation(ctl, plan, seen), [1, 0])
        self.assertEqual(flight.permutation(ctl, NS(order=[2, 0, 1]), seen + [(NS(sid="z"),)]), [1, 0, 2])

    def test_locked_active_and_nonleaf_nodes_do_not_count(self):
        nodes = [NS(key=type("Key", (list,), {"cache_salt": sid})(range(128)), id=i)
                 for i, sid in enumerate(["a", "b", "c", "d"])]
        tree = NS(evictable_host_leaves=nodes, page_size=64, _is_host_leaf=lambda node: node.id != 2)
        self.assertEqual(flight_owner.recoverable(tree, {"a", "b", "c"}, lambda t, n, ct: n.id != 1, 0),
                         [("a", 0, 2)])

    def test_credit_is_audited_and_cannot_duplicate_live_pages(self):
        rank = fixture()
        rank.update(reclaimable=2, free=1, retired_leaves=[("gone", 19, 2)])
        replay = check_global.replay
        decide = flight.resident.methods.decide
        replay(rank, "Ours", 5, decide)
        for credit in [[("gone", 19, 1)], [("a", 19, 2)], [("gone", 19, 1), ("gone", 19, 1)]]:
            rank.update(retired_leaves=credit)
            with self.assertRaisesRegex(ValueError, "leaf credit"):
                replay(rank, "Ours", 5, decide)
