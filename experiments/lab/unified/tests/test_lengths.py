import unittest

from unified.audit.chain import Recovery
from unified.audit.lengths import grouped, recoveries
from unified.core.state import RequestState, Snapshot, TierState


class Lengths(unittest.TestCase):
    def setUp(self):
        self.calls = {("a", 1): Recovery(0, 10, 16, 11, 45, 49),
                      ("b", 1): Recovery(0, 22, 8, 23, 30, 31),
                      ("c", 1): Recovery(0, 15, 9, 15, 26, 30)}
        self.rows: list[dict] = []

        def get(key, now, count, free, demand):
            r = RequestState("a", 16, 10, 1, turn=1, host=4)
            t = TierState(16, 16 - free, 0, 0)
            s = Snapshot(now, now, (r,), t, t, t, 1, 16, host_floors=())
            self.rows.extend([dict(kind="decision", snapshot=s.encode()),
                              dict(kind="issue", key=key, turn=1, ticket=now, count=count, demand=demand),
                              dict(kind="publish", key=key, ticket=now, get_start_us=now)])

        get("a", 10, 4, 4, True)     # Earlier own read is not an overtake.
        get("b", 14, 8, 12, False)   # Space for a, shorter and speculative.
        get("c", 17, 9, 8, True)     # a's own resident pages cannot be reclaimed.
        get("a", 33, 12, 12, True)
        for k, ready, admit in (("a", 35, 41), ("b", 23, 25), ("c", 19, 21)):
            self.rows.append(dict(kind="ready", key=k, turn=1, wall_us=ready))
            if k == "a":
                self.rows.append(dict(kind="ready", key=k, turn=1, wall_us=38))
            self.rows.append(dict(kind="admit", key=k, turn=1, at=admit))

    def test_per_turn_cutoff_and_reread(self):
        data = dict(recoveries(self.rows, self.calls))
        a = data["a", 1]
        self.assertEqual([a[k] for k in ("ready_us", "stable_ready_us", "admission_us", "first_us",
                                         "before_last_get_us")], [25, 28, 31, 35, 23])
        self.assertEqual([a[k] for k in ("other_reads", "other_prefetches", "feasible_reads",
                                         "feasible_shorter", "feasible_prefetches")], [2, 1, 1, 1, 1])
        self.assertEqual(data["b", 1]["other_reads"], 0)
        self.assertEqual(data["b", 1]["before_last_get_us"], 0)

    def test_truncate_each_interval_and_omit_future_arrivals(self):
        rows = grouped(self.rows, self.calls, 17)
        self.assertEqual([r["n"] for r in rows], [0, 1, 0, 1])
        a = rows[-1]
        self.assertEqual((a["ready_us"], a["first_us"], a["before_last_get_us"]), (7, 7, 7))
        self.assertEqual((a["other_reads"], a["feasible_reads"]), (1, 1))

    def test_hit_and_bad_tickets(self):
        calls = {("h", 1): Recovery(0, 4, 13, 4, 7, 8)}
        hit = [dict(kind="ready", key="h", turn=1, wall_us=5), dict(kind="admit", key="h", turn=1, at=6)]
        self.assertEqual(grouped(hit, calls)[2]["before_last_get_us"], 0)
        self.assertRaises(ValueError, grouped, self.rows[:1] + self.rows[2:], self.calls)
        self.assertRaises(ValueError, grouped, self.rows[:-1], self.calls)
