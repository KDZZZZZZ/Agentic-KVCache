import unittest
from copy import deepcopy

from unified.audit.chain import inspect
from unified.core.events import Recorder
from unified.core.state import RequestState, Snapshot, TierState
from unified.policies.registry import policy
from unified.protocols.baseline import engine


class ChainAudit(unittest.TestCase):
    def setUp(self):
        self.barrier = dict(anchor=100, gpu=2, host=4, storage_pages=0)
        self.group = dict(turns=2, gpu=2, host=4, page_us=1, batch=1,
                          sessions=[dict(key="s0", gaps=[10, 10], targets=[1, 1], estimate=1)])
        replies = [dict(rid=f"chain-s0-{i}", due=t, sent=t, first=t + 6, finished=t + 10, ids=[i] * 8)
                   for i, t in enumerate((100, 120, 140))]
        self.data = dict(barrier=self.barrier, replies=replies,
                         output_sha256=engine.digest({r["rid"]: r["ids"] for r in replies}))
        self.rows = self.receipts()

    @staticmethod
    def receipts(prefetch=False, evict_again=False):
        log = Recorder()
        version = 0

        def emit(kind, at, **fields):
            log.emit(kind, at, version, key="s0", wall_us=at, **fields)

        for i, t in enumerate((20, 40), 1):
            resident = prefetch and i == 2
            emit("suspend", t - 9, turn=i, due=t, covered=int(resident), pages=1)
            if resident:
                emit("evict", t - 8, tier="host", reason="native_pressure", count=1, before=1)
            if not prefetch:
                emit("return", t, turn=i, due=t)
            version = i
            start = t - 6 if prefetch else t
            s = Snapshot(start, i, (RequestState("s0", 1, t, 1, turn=i),), TierState(2, 0, 0, 0),
                         TierState(4, 0, 0, 0), TierState(1, 1, 0, 0), 1, 1)
            log.emit("decision", start, i, wall_us=start, snapshot=s.encode(),
                     plan=policy("MDD" if prefetch else "Native").decide(s).encode(), planning_ns=3)
            emit("reserve", start, ticket=i, start=0, count=1, turn=i)
            emit("issue", start, ticket=i, start=0, count=1, turn=i, due=t, demand=not prefetch)
            emit("transfer_done", start + 2, ticket=i)
            emit("publish", start + 2, ticket=i, start=0, count=1, origin_version=i,
                 get_start_us=start, get_end_us=start + 1)
            if resident and evict_again:
                emit("evict", t - 1, tier="host", reason="native_pressure", count=1, before=1)
            if prefetch:
                emit("return", t, turn=i, due=t)
            emit("ready", t + 2, turn=i, due=t, host=1, gpu=0)
            emit("admit", t + 3, turn=i, due=t)
            emit("batch_entry", t + 3, prefix_tokens=64)
            emit("release", t + 8)
            emit("released", t + 9)
        log.emit("complete", 50, 2, wall_us=50)
        return log.rows

    def check(self, rows):
        return inspect(iter(rows), "Native", self.group, self.data, self.barrier)

    def test_wrong_tier_rejected_before_replay(self):
        self.group["host"] = 8
        self.assertRaisesRegex(ValueError, "capacity", self.check, self.rows)

    def test_changed_read_geometry_or_illegal_write_reservation(self):
        for field in ("page_us", "batch"):
            with self.subTest(field=field):
                rows = deepcopy(self.rows)
                next(e for e in rows if e["kind"] == "decision")["snapshot"][field] = 2
                self.assertRaisesRegex(ValueError, "geometry", self.check, rows)
        for tier, pages in (("host", -1), ("host", 2), ("gpu", 1), ("storage", 1)):
            with self.subTest(tier=tier, pages=pages):
                rows = deepcopy(self.rows)
                next(e for e in rows if e["kind"] == "decision")["snapshot"][tier][-1] = pages
                self.assertRaisesRegex(ValueError, "write reservation", self.check, rows)
        next(e for e in self.rows if e["kind"] == "decision")["snapshot"]["host"][-1] = 1
        self.check(self.rows)

    def test_timely_initial_and_evicted_pages(self):
        def counts(evict_again):
            rows = self.receipts(prefetch=True, evict_again=evict_again)
            a = inspect(rows, "MDD", self.group, self.data, self.barrier)["cohorts"]["all"]
            return a["initial_missing"], a["timely_pages"], a["dynamic_timely_pages"], a["all_timely_pages"]

        self.assertEqual(counts(False), (1, 1, 1, 2))
        # A published page lost again before the return cannot count as timely.
        self.assertEqual(counts(True), (1, 1, 0, 1))

    def test_registration_and_competition(self):
        a = self.check(self.rows)["cohorts"]["all"]
        self.assertEqual((a["registration_us"], a["late_registrations"], a["window_us"]), (2, 0, 18))
        self.assertEqual(a["competing_decisions"], 0)

    def test_cannot_invent_prefetch_history_for_an_age_guard(self):
        rows = deepcopy(self.rows)
        next(e for e in rows if e["kind"] == "decision")["snapshot"]["prefetched"] = ["s0"]
        self.assertRaisesRegex(ValueError, "prior prefetch", self.check, rows)

    def test_same_key_different_turn(self):
        report = self.check(self.rows)
        a = report["cohorts"]["all"]
        self.assertEqual([a[k] for k in ("n", "first_us", "finished_us", "ready_us", "admission_us",
                                         "read_pages", "reread_pages")], [2, 12, 20, 4, 6, 2, 0])
        self.assertEqual(report["parity"], 2)

    def test_bad_receipts(self):
        for kind, field, bad in (("suspend", "due", 21), ("reserve", "turn", 2), ("issue", "start", 1),
                                 ("publish", "origin_version", 0), ("transfer_done", "ticket", 2),
                                 ("batch_entry", "prefix_tokens", 63), ("release", "kind", "released"),
                                 ("publish", "kind", "discard"), ("ready", "at", 99),
                                 ("decision", "version", 2), ("return", "turn", 2),
                                 ("suspend", "at", 1), ("suspend", "wall_us", 5)):
            with self.subTest(kind=kind, field=field):
                rows = deepcopy(self.rows)
                next(e for e in rows if e["kind"] == kind)[field] = bad
                self.assertRaises(ValueError, self.check, rows)
        for kind in ("released", "complete", "publish", "batch_entry"):
            self.assertRaises(ValueError, self.check, [e for e in self.rows if e["kind"] != kind])

    def test_client_output_and_due(self):
        for field, value in (("ids", [8] * 8), ("rid", "chain-s0-0"), ("due", 121), ("first", 118)):
            with self.subTest(field=field):
                data = deepcopy(self.data)
                data["replies"][1][field] = value
                self.assertRaises(ValueError, inspect, self.rows, "Native", self.group, data, self.barrier)
        self.data["replies"].pop()
        self.assertRaises(ValueError, self.check, self.rows)

    def test_missing_turn_and_snapshot_mismatch(self):
        rows = deepcopy(self.rows)
        del next(e for e in rows if e["kind"] == "return")["turn"]
        self.assertRaises(ValueError, self.check, rows)
        rows = deepcopy(self.rows)
        next(e for e in rows if e["kind"] == "decision")["snapshot"]["requests"][0][3] = 99
        self.assertRaises(ValueError, self.check, rows)

    def test_geometry_identity_excludes_anchor(self):
        a = self.check(self.rows)
        self.barrier["anchor"] += 200
        for r in self.data["replies"]:
            for t in ("first", "sent", "due", "finished"):
                r[t] += 200
        self.assertEqual(a, self.check(self.rows))
