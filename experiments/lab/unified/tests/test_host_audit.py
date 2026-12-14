"""Small host-only receipts, with a shared admission slot and a two-page pool."""
import unittest

from unified.audit.host import audit
from unified.executor.reclamation import protocol


class HostAudit(unittest.TestCase):
    def setUp(self):
        sessions = [dict(key="a", targets=[2] + [1] * 5, gaps=[20] + [10] * 5),
                    dict(key="b", targets=[1] * 6, gaps=[180] + [10] * 5)]
        self.group: dict = dict(sessions=sessions, host=2, batch=1, page_us=3, hold_us=10, max_running=1, turns=6)
        self.rows: list[dict] = []
        version = 0

        def emit(kind, at, key=None, **fields):
            self.rows.append(dict(kind=kind, at=at, version=version, key=key, **fields))

        def allocate(at, key, purpose, count, free, cuts):
            common = dict(target=key, purpose=purpose, requested=count, free=free, gap=count - free)
            emit("capacity", at, **common, turn=int(purpose == "demand"), commit=True, feasible=True,
                 cuts=cuts, protected_gap=0, reclaim="lru", respect_order=purpose != "write")
            for victim, end, keep in cuts:
                emit("evict", at, victim, tier="host", before=end, count=end - keep, target=key, reason="plan")
            emit("capacity_done", at, **common, reclaimed=count - free, free_after=count)

        for at, key, count, due, cuts in [(0, "a", 2, 30, []), (10, "b", 1, 200, [["a", 2, 1]])]:
            allocate(at, key, "write", count, 0 if cuts else count, cuts)
            emit("initial_admit", at, key, turn=0)
            emit("initial_done", at + 10, key, turn=0)
            emit("host_write", at + 10, key, turn=1, start=0, count=count, write_us=17)
            emit("suspend", at + 10, key, turn=1, pages=count, covered=count, due=due)

        for key, due, pages in [("a", 30, 2), ("b", 200, 1)]:
            emit("return", due, key, turn=1, due=due)
            version += 1
            emit("decision", due, snapshot={"host_floors": []}, plan=dict(read_order=[key], retention={}),
                 planning_ns=9)
            allocate(due, key, "demand", 1, 0 if key == "a" else 1, [["b", 1, 0]] if key == "a" else [])
            extent = dict(start=pages - 1, count=1, ticket=version)
            emit("reserve", due, key, **extent, turn=1)
            emit("issue", due, key, **extent, turn=1, demand=True, due=due)
            emit("transfer_done", due + 3, key, ticket=version)
            emit("publish", due + 3, key, **extent, origin_version=version,
                 get_start_us=version * 10000, get_end_us=version * 10000 + 700)
            for turn in range(1, 7):
                if turn > 1:
                    if pages == 2:
                        emit("host_shrink", due - 10, key, turn=turn, count=1)
                        pages = 1
                    emit("suspend", due - 10, key, turn=turn, pages=pages, covered=pages, due=due)
                    emit("return", due, key, turn=turn, due=due)
                now = due + (3 if turn == 1 else 0)
                emit("ready", now, key, turn=turn, due=due, host=pages, gpu=0)
                emit("verified", now + 1, key, turn=turn, count=pages)
                emit("admit", now + 1, key, turn=turn, due=due)
                emit("release", now + 11, key)
                emit("released", now + 11, key)
                due = now + 21
        emit("complete", due - 10, host_free=0)

    def check(self, rows):
        return audit(iter(rows), self.group, "Ours", protocol("Ours", "lru"))

    def test_logical_wait_excludes_physical_io_and_initial_calls(self):
        self.assertEqual(self.check(self.rows),
                         dict(n=12, ready_us=6, admission_us=18, queue_us=12, get_us=1400, write_us=34,
                              read_pages=2, written_pages=3, verified_pages=13, peak_running=1, planning_ns=18,
                              returns_in_read=0, hits_in_read=0, prefetch_reads=0, prefetch_after_deferral=0))

    def test_bad_receipts(self):
        for kind, change in (("capacity", dict(reclaim="plan")), ("host_write", dict(start=1)),
                             ("host_shrink", dict(count=2)), ("suspend", dict(due=31)),
                             ("return", dict(at=29)), ("transfer_done", dict(at=32)),
                             ("publish", dict(get_end_us=9)), ("ready", dict(host=1)), ("ready", dict(at=34)),
                             ("verified", dict(count=1)), ("admit", dict(at=35)),
                             ("release", dict(at=43)), ("complete", dict(host_free=1))):
            with self.subTest(kind=kind):
                rows = self.rows.copy()
                i = next(i for i, e in enumerate(rows) if e["kind"] == kind)
                rows[i] = dict(rows[i], **change)
                self.assertRaises(ValueError, self.check, rows)
        for kind in ("verified", "initial_done", "released", "host_write", "complete"):
            self.assertRaises(ValueError, self.check, [e for e in self.rows if e["kind"] != kind])

    def test_initial_and_recovery_share_slots(self):
        self.group["sessions"].append(dict(key="c", gaps=[1] * 6, targets=[1] * 6))
        i = next(i for i, e in enumerate(self.rows) if e["kind"] == "admit" and e["turn"] == 2)
        rows = self.rows[:i + 1]
        rows.append(dict(rows[0], at=55, version=1, target="c", requested=1, free=1))
        rows.append(dict(rows[1], at=55, version=1, target="c", requested=1, free=1, free_after=1))
        rows.append(dict(rows[2], at=55, version=1, key="c"))
        with self.assertRaisesRegex(ValueError, "admission limit"):
            self.check(rows)
