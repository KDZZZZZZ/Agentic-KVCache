"""Protocol and receipt tamper tests. Optional pinned SGLang CPU checks."""
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace as Obj
import unittest

from unified.audit.metrics import inspect
from unified.backends.sglang.observation import Observation
from unified.backends.sglang.owner import Owner
from unified.core.events import events
from unified.core.state import RequestState
from unified.protocols.copilot import wave, PACKS, SIZES
from unified.protocols.trial import write
from unified.run import matrix


class Protocol(unittest.TestCase):
    def test_pilot_and_rotation(self):
        methods = ["Ours", "MDD", "Native", "TripleKV", "CacheWise"]
        tasks = list(matrix("sglang", SIZES, PACKS, methods, 3, 0))
        self.assertEqual(len({json.dumps(t, sort_keys=True) for t in tasks}), 135)
        self.assertEqual([t["policy"] for t in tasks[:2]], methods[:2])
        self.assertEqual([t["policy"] for t in tasks[5:10]], methods[1:] + methods[:1])
        self.assertEqual(sum(s["pages"] for s in wave("test1", 64)["sessions"]), 679)

    def test_pending_dma(self):
        b = object.__new__(Observation)
        cd = Obj(value=1, host_value=1, lock_ref=0, host_lock_ref=0)
        node = Obj(component_data=[cd], write_through_pending_id=0, load_back_pending_id=None)
        b.path = lambda k: [(0, 4, node)]
        row = RequestState("x", 4, 10, 1)
        self.assertEqual(b.observe(row).host, 0)
        node.write_through_pending_id, node.load_back_pending_id = None, 1
        self.assertEqual(b.observe(row).gpu, 0)
        self.assertEqual(b.observe(row).host_locked, 4)

    @unittest.skipUnless(os.getenv("UNIFIED_TEST_SGLANG"), "requires prepared pinned SGLang")
    def test_owner_callbacks_and_tamper_detection(self):
        # Real tree, host pool and storage. The batch-adder callback is driven
        # by this test so this is never placed in the P3 results directory.
        from unified.backends.sglang.host_check import fixture, seed, transfer, drain, compare
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            group = wave("test1", 2)
            for r in group["sessions"]:
                r["due"] = 0
            group["host"] = sum(r["pages"] for r in group["sessions"])
            b, pool, store = fixture(group["host"], tmp, group["sessions"])
            self.addCleanup(store.close)
            self.addCleanup(b.close)
            ids = seed(b, pool, store)
            transfer(b, "s0", 0, 4)
            hold = b.pin("s0", 1)
            self.assertEqual(b.evict("host", "s0", 4), 3)
            b.unpin(hold)
            drain(b)
            write(dest / "owner.json", dict(group=group, policy="Ours"))
            owner = Owner(Obj(tree_cache=b.cache, kv_control_service=None), dest / "owner.json")
            self.addCleanup(owner.backend.close)
            (dest / "armed").touch()
            pending = {r["key"]: Obj(rid="restore-" + r["key"], prefix_len=r["pages"] * 64,
                                     host_loaded_length=r["pages"] * 64) for r in group["sessions"]}
            self.assertFalse(owner.managed(Obj(rid="warm-s0")))
            deadline = time.monotonic() + 20
            while not owner.finished and time.monotonic() < deadline:
                owner.tick()
                for k, req in tuple(pending.items()):
                    if owner.allow(req):
                        compare(b, pool, ids, k)
                        owner.admitted(req)
                        owner.released(req)
                        del pending[k]
                time.sleep(.001)
            self.assertTrue(owner.finished)
            rows = list(events(dest / "events.jsonl.gz"))
            self.assertGreater(inspect(rows, "Ours", group, True)["parity"], 0)
            next(e for e in rows if e["kind"] == "publish")["ticket"] += 1
            self.assertRaises(ValueError, inspect, rows, "Ours", group, True)
            drain(b)
