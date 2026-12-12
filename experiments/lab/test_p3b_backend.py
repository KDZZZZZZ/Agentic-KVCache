"""Check planner parity and native control calls offline on private prefixes."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import methods  # Initializes the archived simulator import paths.
import gpu_replay
import simulator
from p3b_scale.backend import Controller, choose


POLICIES = ("A", "MDD-Base", "TripleKV-Oracle", "Ours", "MDD-Exact")
CASES = (
    ([(2, 0, 20, 1), (3, 1, 30, 2)], 5, 2),
    ([(6, 4, 5, 8), (4, 2, 5, 3), (2, 0, 0, 1)], 6, 3),
    ([(4, 4, 0, 2), (3, 2, 18, 8), (5, 0, 1, 1)], 8, 2),
    ([(10, 0, 20, 1), (5, 3, 18, 7), (8, 7, 3, 2), (1, 0, 2, 9)], 10, 4),
)


class BackendDecisions(unittest.TestCase):
    def test_p1_planners(self):
        for name in POLICIES:
            for jobs, capacity, delta in CASES:
                with self.subTest(name=name, jobs=jobs):
                    expected = simulator.decide(name, jobs, capacity, delta)
                    self.assertEqual(methods.decide(name, jobs, capacity, delta), expected)
                    self.assertEqual(choose(name, jobs, capacity, delta), expected)

    def test_p1_plugin(self):
        jobs, capacity, delta = CASES[1]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "Example.py"
            path.write_text("from policies import decide as builtin\n"
                            "def decide(jobs, capacity, delta):\n"
                            "    return builtin('D', jobs, capacity, delta)\n")
            self.assertEqual(choose(path.stem, jobs, capacity, delta, extension=path),
                             simulator.decide("D", jobs, capacity, delta))

    def test_reject_bad_plugin(self):
        jobs, capacity, delta = CASES[0]
        with TemporaryDirectory() as tmp:
            for name, expr in (("Duplicate", "(0, 0), (0, 0), (0, 0)"),
                               ("Overkeep", "(0, 1), (1, 0), (0, 0)"),
                               ("Negative", "(0, 1), (0, 0), (-1, 0)")):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    path = Path(tmp) / f"{name}.py"
                    path.write_text("from policies import Decision\n"
                                    "def decide(jobs, capacity, delta):\n"
                                    f"    return Decision({expr})\n")
                    choose(name, jobs, capacity, delta, extension=path)


class FakeEngine:
    page = 64
    capacity = 8

    def __init__(self):
        self.observed = []
        self.requests = []
        self.actions = []

    async def coverage(self, sid, ids):
        self.observed.append((sid, len(ids)))
        return ([], [(0, self.page)]) if sid == "first" else ([], [])

    async def request(self, route):
        self.requests.append(route)
        return {"experiment_pool": {"host_free_tokens": (self.capacity - 1) * self.page}}

    async def action(self, kind, sid, ids, **options):
        self.actions.append((kind, sid, len(ids), options))
        return True


class BackendControl(unittest.IsolatedAsyncioTestCase):
    async def test_shared_engine_interface(self):
        for name in POLICIES:
            with self.subTest(name=name):
                engine = FakeEngine()
                events = []

                def emit(event, **values):
                    events.append((event, values))

                delta = 5_000_000
                ctl = Controller(engine, name, delta, 2, emit)
                now = gpu_replay.clock()
                ctl.wait(gpu_replay.Wait("first", [10] * 192, now + delta, 101))
                ctl.wait(gpu_replay.Wait("second", [20] * 256, now + 2 * delta, 102))
                await ctl.tick()
                self.assertCountEqual(engine.observed, [("first", 192), ("second", 256)])
                self.assertEqual(engine.requests, ["/v1/kv/capabilities"])
                self.assertEqual([data for event, data in events if event == "snapshot"],
                                 [dict(pending=2, jobs=2, free=7, missing=2)])
                plans = [data for event, data in events if event == "plan"]
                if name == "A":
                    self.assertEqual(engine.actions, [])
                    self.assertEqual(plans, [])
                else:
                    self.assertEqual(len(plans), 1)
                    plan = plans[0]
                    self.assertEqual([(n, r, u) for n, r, _, u in plan["jobs"]], [(3, 1, 101), (4, 0, 102)])
                    expected = simulator.decide(name, plan["jobs"], engine.capacity, delta)
                    self.assertEqual(tuple(plan["order"]), expected.order)
                    self.assertEqual(tuple(plan["keep"]), expected.keep)
                    self.assertEqual(tuple(plan["delay"]), expected.delay)
                    reads = [(sid, size) for kind, sid, size, _ in engine.actions if kind == "prefetch"]
                    self.assertEqual(len(reads), 1)
                    if name == "MDD-Base":
                        self.assertEqual(reads, [("first", 192)])
                    if name == "TripleKV-Oracle":
                        self.assertIsInstance(plan["projection"], dict)
                        target, count = plan["projection"]["target"]
                        self.assertEqual(reads, [(plan["session_ids"][target],
                                                  (plan["jobs"][target][1] + count) * engine.page)])
                ctl.arrive("first")
                ctl.arrive("second")
                self.assertFalse(ctl.pending)
                await ctl.tick()
                self.assertFalse(ctl.claims)
