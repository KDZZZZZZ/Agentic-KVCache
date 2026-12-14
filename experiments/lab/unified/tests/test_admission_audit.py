import unittest

from unified.audit.admission import prefill, timing, select
from unified.audit.chain import Recovery
from unified.core.state import RequestState, Snapshot, TierState
from unified.policies.registry import P1


class AdmissionAudit(unittest.TestCase):
    def setUp(self):
        self.calls = {("a", 1): Recovery(0, 1, 4, 2, 25_000_000, 25_000_001),
                      ("b", 1): Recovery(0, 2, 4, 3, 41_000_000, 41_000_001)}

        def event(kind, key, t, **kw):
            return dict(kind=kind, key=key, at=t, wall_us=t, turn=1, **kw)

        self.rows = [event("ready", "a", 5), event("ready", "b", 6), event("new_miss", "b", 7),
                     event("admit", "a", 20_000_000), event("batch_entry", "a", 20_000_001, overtaken_initial=3),
                     event("ready", "b", 30_000_000), event("admit", "b", 40_000_000),
                     event("batch_entry", "b", 40_000_001, ready_shift=-1)]

    def test_last_ready_and_partial_interval(self):
        d = timing(self.rows, self.calls)
        self.assertEqual((d["ready_us"], d["stable_ready_us"], d["admission_us"], d["first_us"]),
                         (8, 30_000_002, 59_999_997, 65_999_997))
        self.assertEqual((d["queue_us"], d["queue_before_37630ms_us"], d["admit_to_first_us"]),
                         (29_999_995, 27_629_995, 6_000_000))
        self.assertEqual([d[f"admitted_{i}s"] for i in (20, 25, 30, 40)], [1, 1, 1, 2])
        self.assertEqual((d["peak_ready"], d["passed_initial"], d["shifted_ready"]), (2, 1, 1))
        self.assertEqual((d["before_last_get_us"], d["other_stable_ready_us"], d["peak_unready"]), (0, 30_000_002, 2))

    def test_count_only_last_get_including_reread_after_new_miss(self):
        def get(ticket, start):
            return [dict(kind="issue", key="b", turn=1, ticket=ticket, at=start-1),
                    dict(kind="publish", key="b", ticket=ticket, at=start+1, get_start_us=start)]

        rows = get(1, 1) + get(2, 4) + self.rows[:3] + get(3, 9) + self.rows[3:]
        d = timing(iter(rows), self.calls)
        self.assertEqual((d["before_last_get_us"], d["other_stable_ready_us"]), (7, 29_999_995))
        self.assertEqual(d["before_last_get_us"] + d["other_stable_ready_us"] +
                         d["queue_us"] + d["admit_to_first_us"], d["first_us"])
        self.assertEqual(timing(get(1, 1) + self.rows, self.calls)["before_last_get_us"], 0)
        self.assertRaises(ValueError, timing, rows[1:], self.calls)

    def test_weighted_window_and_rejection_causes(self):
        def decision(v, t, free, legal, pressure):
            tier = TierState(32, 32 - 3 - free, 0, legal, reserved=1, write_reserved=2)
            row = RequestState("b", 4, 2, 1, host=4 if v == 1 else 1)
            state = Snapshot(t, v, (row,), tier, tier, tier, 1, 1)
            return dict(kind="decision", version=v, at=t, reasons=[pressure], snapshot=state.encode())

        def hold(v, reason, wanted, accepted=0):
            return dict(kind="retention", version=v, reason=reason, wanted=wanted, accepted=accepted)

        rows = self.rows[:3] + [decision(1, 10_000_000, 2, 4, "write_pressure"),
                               hold(1, "progress", 3), hold(1, "pinned", 6, 6),
                               hold(1, "unsafe_split", 2)] + self.rows[3:4] + [
            decision(2, 20_000_000, 5, 7, "demand_pressure"), hold(2, "progress", 4)
        ] + self.rows[4:-1] + [decision(3, 40_000_000, 0, 0, "write_pressure"), hold(3, "progress", 7),
                               self.rows[-1]]
        d = timing(iter(rows), self.calls)
        self.assertEqual([d[k] for k in ("wanted_pages", "accepted_pages", "write_rejected_pages",
                                          "demand_rejected_pages", "unsafe_split_pages")], [22, 6, 10, 4, 2])
        self.assertEqual((d["write_pressure_40s"], d["demand_pressure_40s"]), (1, 1))
        self.assertEqual((d["mean_free_40s"], d["mean_free_plus_evictable_40s"]), (4, 10))
        self.assertAlmostEqual(d["mean_returned_missing_40s"], 2/3)
        self.assertRaises(ValueError, timing, rows[:4] + [hold(2, "progress", 3)] + rows[4:], self.calls)

    def test_select_uses_every_policy_and_never_holdout_scores(self):
        rows = [dict(pack="cal", size=256, tier="tight", policy=p, n=1536, repeat=0,
                     admission="fcfs", max_running=cap, first_us=100 if cap == 16 else 110)
                for p in P1 for cap in (16, 24)]
        next(r for r in rows if r["policy"] == "Ours" and r["max_running"] == 24)["first_us"] = 70
        self.assertEqual(select(rows), (16, "fcfs"))
        self.assertRaises(ValueError, select, rows[:-1])
        self.assertRaises(ValueError, select, rows + rows[:1])
        rows[-1]["pack"] = "test1"
        self.assertRaises(ValueError, select, rows)

    def test_reject_incomplete_and_invalid_order(self):
        for i in (0, 2, 3, 4, 5, 6, 7):
            with self.subTest(i=i):
                self.assertRaises(ValueError, timing, self.rows[:i] + self.rows[i+1:], self.calls)

    def test_prefill_after_health_half_open_seconds(self):
        def batch(second, new, running):
            return (f"[2026-12-12 22:20:{second:02d} PID23] Prefill batch, #new-seq: {new}, "
                    f"#new-token: 264, #cached-token: 0, token usage: 0.02, #running-req: {running},")
        log = "\n".join([batch(0, 1, 0), 'INFO: "GET /health HTTP/1.1" 200 OK',
                         batch(2, 1, 0), batch(11, 2, 13), batch(12, 2, 14), batch(31, 1, 13), batch(32, 1, 14)])
        d = prefill(log, 16)
        self.assertEqual((d["full_batches"], d["prefill_batches"], d["full_pct"], d["mean_running"]),
                         (1, 2, 50, 15))
        self.assertEqual((d["peak_running"], d["peak_running_10_30"]), (16, 16))
        self.assertRaises(ValueError, prefill, log, 15)
        self.assertRaises(ValueError, prefill, log.replace("200 OK", "503"), 16)
