import unittest
from dataclasses import replace

from unified.audit.host import audit
from unified.backends.sglang.host_replay import HostScheduler, replay_chain
from unified.backends.simulator import Simulator
from unified.core.events import Recorder
from unified.core.state import RequestState
from unified.executor.reclamation import protocol
from unified.policies.registry import policy


class MemoryHost(Simulator):
    """Exercise the event clock without a file system, CUDA or a serving runtime."""

    def __init__(self, group):
        rows = [RequestState(s["key"], 1, 0, 0, phase="idle") for s in group["sessions"]]
        super().__init__(rows, group["host"], 1, group["page_us"])
        self.copies = {tier: dict.fromkeys(keys, 0) for tier, keys in self.copies.items()}
        self.write_reserved = self.reserved = 0
        self.time = 0

    def observe(self, r):
        return replace(r, host=self.copies["host"][r.key], host_locked=0)

    def sample(self, rows, ticket):
        r, g, h, f = super().sample(rows, ticket)
        self.reserved = h.reserved
        return r, g, replace(h, write_reserved=self.write_reserved), f

    def host_free(self):
        return self.capacity["host"] - sum(self.copies["host"].values()) - self.reserved - self.write_reserved

    def finish(self, ticket, live):
        self.last_io = (self.time, self.time + 7)
        self.time += 7
        return super().finish(ticket, live)

    def write_prefix(self, key, tokens):
        old = self.copies["host"][key]
        self.copies["host"][key] = pages = len(tokens) // 64
        return dict(start=old, count=max(0, pages - old), write_us=5 if pages > old else 0)


class HostReplay(unittest.TestCase):
    def test_returns_during_read_and_new_host_writes(self):
        targets = [2, 3, 1, 2, 2, 2]
        group = dict(turns=6, batch=4, max_running=2, gpu=16, host=5, page_us=10, hold_us=5,
                     sessions=[dict(key=k, targets=targets, gaps=[t, 3, 7, 9, 9, 11],
                                    inputs=[[0] * (64 * n) for n in targets]) for k, t in
                               (("a", 6), ("b", 20), ("c", 5))])
        b, log = MemoryHost(group), Recorder()
        rule = protocol("Native", "lru")
        replay_chain(group, b, policy("Native"), log, rule, lambda k: b.copies["host"][k])
        result = audit(log.rows, group, "Native", rule)
        self.assertEqual(result["n"], 18)
        self.assertEqual(result["written_pages"], 12)
        self.assertEqual(result["verified_pages"], 3 * sum(targets))
        self.assertEqual(b.write_reserved, 0)
        self.assertEqual(result["peak_running"], 2)
        self.assertGreater(result["hits_in_read"], 0)
        self.assertTrue(any(e["kind"] == "host_shrink" for e in log.rows))
        self.assertTrue(any(e["kind"] == "ready" and e["key"] == "c" and e["at"] == e["due"] == 15
                            for e in log.rows))
        self.assertGreater(result["read_pages"], 0)

    def test_demand_first_is_stable_and_keeps_plan(self):
        from unified.core.plan import Plan
        order = ("p", "b", "a", "q")
        rows = [RequestState(k, 1, due, 1) for k, due in zip(order, (4, 2, 1, 5), strict=True)]
        b = Simulator(rows, 3, 1, 1)
        b.copies = {tier: dict.fromkeys(order, 0) for tier in b.copies}
        s = HostScheduler(rows, b, None, Recorder(), 1, 1)
        s.plan = Plan(1, order, dict.fromkeys(order, 0), order[::-1], order, dict.fromkeys(order, 0))
        s.now = 2
        self.assertEqual(list(s.eligible()), ["b", "a", "p", "q"])
        self.assertEqual(s.plan.read_order, order)
        s.speculated.add("p")
        self.assertEqual(list(s.eligible()), ["b", "a", "q"])
