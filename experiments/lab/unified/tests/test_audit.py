"""Protocol and receipt tamper tests. Optional pinned SGLang CPU checks."""
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

from unified.audit.metrics import inspect
from unified.audit import metrics
from unified.protocols.baseline import engine
from unified.backends.sglang.observation import Observation
from unified.backends.sglang.owner import Owner
from unified.core.events import events, Recorder
from unified.core.state import RequestState, Snapshot, TierState
from unified.policies.registry import policy
from unified.protocols.copilot import wave, PACKS, SIZES
from unified.protocols.trial import write
from unified.run import matrix


class Protocol(unittest.TestCase):
    def test_warm_and_streaming_cohorts(self):
        barrier = dict(anchor=100, storage_pages=3)
        sessions = [dict(key=k, pages=1, due=10, estimate=1) for k in "abc"]
        group = dict(sessions=sessions)
        warm = [dict(rid=f"warm-{k}", ids=[0], sent=5, finished=6) for k in "abc"]
        replies = [dict(rid=f"restore-{k}", ids=[7]*8, due=110, sent=111, first=ts, finished=150)
                   for k, ts in zip("abc", (115, 116, 117))]
        data = dict(barrier=barrier, warm=warm, replies=replies,
                    output_sha256=engine.digest({r["rid"]: r["ids"] for r in warm + replies}))
        self.assertEqual(metrics.outputs(data, barrier, group), data["output_sha256"])
        rows = tuple(RequestState(**r, host=int(i < 2), gpu=int(i == 0)) for i, r in enumerate(sessions))
        s = Snapshot(10, 1, rows, TierState(1, 1, 0, 0), TierState(2, 2, 0, 0), TierState(3, 3, 0, 0), 1, 1)
        log = Recorder()
        log.emit("decision", 10, 1, snapshot=s.encode(), plan=policy("Native").decide(s).encode(), planning_ns=0)
        for key in "abc":
            for kind in ("return", "ready", "admit", "batch_entry", "release", "released"):
                log.emit(kind, 12, 1, key=key, due=10)
        log.emit("complete", 13, 1)
        with patch.object(metrics, "reference", return_value=None):
            out = inspect(log.rows, "Native", group, True, replies)["cohorts"]
            self.assertEqual([out[c]["first_us"] for c in ("all", "opening", "storage")], [18, 13, 7])
            self.assertIsNone(inspect(log.rows, "Native", group, True)["cohorts"]["all"]["first_us"])
            self.assertRaises(ValueError, inspect, log.rows, "Native", group, True,
                              [dict(replies[0], first=111), *replies[1:]])
        for field, value in (("due", 109), ("sent", 109), ("first", 110), ("first", 151)):
            with patch.dict(replies[0], {field: value}):
                self.assertRaises(ValueError, metrics.outputs, data, barrier, group)
        del replies[0]["first"]
        self.assertRaises(ValueError, metrics.outputs, data, barrier, group)

    def test_chain_final_storage_includes_superseded_pages(self):
        group = dict(sessions=[dict(targets=[7, 4, 6]), dict(targets=[3, 5, 3])])
        metrics.check_storage(group, {"storage_pages": 14})
        for bad in ({}, {"storage_pages": 9}, {"storage_pages": 15}):
            self.assertRaises(ValueError, metrics.check_storage, group, bad)

    def test_wait_integral_partitions_elapsed_time(self):
        # Two recoveries wait over [5, 17) and [8, 11). The single read
        # runs during [6,10) and publishes at 12, so 6 + 3 + 6 = 15.
        x = metrics.overlap([(5, 17), (8, 11)], [(6, 10, 12)])
        self.assertEqual(x, dict(get_us=4, wait_during_get_us=6, wait_during_publish_us=3,
                                wait_outside_io_us=6))
        self.assertRaises(ValueError, metrics.overlap, [(0, 30)], [(1, 4, 5), (4, 6, 9)])

    def test_recompute_output_identity_and_check_opening(self):
        group = wave("test1", 2)
        barrier = dict(anchor=100, storage_pages=sum(r["pages"] for r in group["sessions"]),
                       host=group["host"], gpu=group["gpu"])
        def rows(stage, n, time):
            return [dict(rid=f"{stage}-{r['key']}", ids=[7] * n, sent=time, finished=time + 1)
                    for r in group["sessions"]]
        data = dict(barrier=barrier, warm=rows("warm", 1, 1), replies=rows("restore", 8, 200))
        data["output_sha256"] = engine.digest({r["rid"]: r["ids"] for r in data["warm"] + data["replies"]})
        self.assertEqual(metrics.outputs(data, barrier, group), data["output_sha256"])
        self.assertRaises(ValueError, metrics.outputs, data, dict(barrier, storage_pages=1), group)
        data["replies"][0]["ids"][0] = 3
        self.assertRaises(ValueError, metrics.outputs, data, barrier, group)
        data["replies"][0] = data["replies"][1]
        self.assertRaises(ValueError, metrics.outputs, data, barrier, group)

    def test_warm_admission_waits_for_native_backup(self):
        c = Obj(ongoing_backup={}, ongoing_write_through={})
        owner = object.__new__(Owner)
        owner.backend, owner.state, owner.lookup = Obj(cache=c), None, {"restore-s0": "s0"}
        warm = Obj(rid="warm-s1")
        self.assertTrue(owner.allow(warm))
        for pending in (c.ongoing_write_through, c.ongoing_backup):
            pending[0] = object()
            self.assertFalse(owner.allow(warm))
            self.assertTrue(owner.allow(Obj(rid="health")))
            self.assertFalse(owner.allow(Obj(rid="restore-s0")))
            pending.clear()
        self.assertTrue(owner.allow(warm))

    def test_pilot_and_rotation(self):
        methods = ["Ours", "MDD", "Native", "TripleKV", "CacheWise"]
        tasks = list(matrix("sglang", SIZES, PACKS, methods, 3, 0))
        self.assertEqual(len({json.dumps(t, sort_keys=True) for t in tasks}), 135)
        self.assertEqual([t["policy"] for t in tasks[:2]], methods[:2])
        self.assertEqual([t["size"] for t in tasks[:15]], [64] * 5 + [128] * 5 + [256] * 5)
        self.assertEqual([t["policy"] for t in tasks if t["repeat"] == 1
                          and t["size"] == 64 and t["pack"] == "test1"], methods[1:] + methods[:1])
        orders = [[t["policy"] for t in tasks[i:i+5]] for i in range(0, len(tasks), 5)]
        self.assertEqual(sum(g.index("Ours") < g.index("MDD") for g in orders), 14)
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
