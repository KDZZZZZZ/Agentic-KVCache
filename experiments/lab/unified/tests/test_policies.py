import unittest
from pathlib import Path
import tempfile
import random
import shutil
from unified.protocols.baseline import engine
from unified.policies.registry import P1, policy
from unified.policies.fast import decide, compile_kernel
from unified.audit.parity import parity
from unified.core.state import RequestState
from unified.core.events import Recorder
from unified.executor.scheduler import Scheduler
from unified.executor.replay import replay
from unified.backends.simulator import Simulator


class Policies(unittest.TestCase):
    def test_stateful_replay(self):
        rows = [RequestState(str(i), 3 + i % 2, 3 * i + 1, 10) for i in range(12)]
        for name in P1:
            log = Recorder()
            s = Scheduler(rows, Simulator(rows, 16, 7, 2, 3), policy(name), log, 2, 2)
            replay(s, turns=2)
            self.assertEqual(parity(log.rows, policy(name)), s.version)
            if name == "Native":
                self.assertTrue(all(e["demand"] for e in log.rows if e["kind"] == "issue"))

    @unittest.skipUnless(shutil.which("rustc"), "requires rustc")
    def test_rust(self):
        rng = random.Random(417)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "order.so"
            compile_kernel(path)
            for i in range(1000):
                n = rng.randint(1, 25)
                d, u = rng.randint(1, 20), rng.randint(0, 1000)
                jobs = [(p, rng.randint(0, p), rng.randint(0, 50) * d, u)
                        for p in (rng.randint(1, 32) for _ in range(n))]
                cap = max(max(j[0] for j in jobs), sum(j[1] for j in jobs)) + rng.randrange(6)
                for method in ("Ours", "MDD-Base"):
                    self.assertEqual(decide(path, method, jobs, cap, d),
                                     engine.methods.decide(method, jobs, cap, d), i)
