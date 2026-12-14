"""Capacity plans must agree with the physically committed suffixes."""
from copy import deepcopy
import unittest

from unified.audit.admission import _pressure
from unified.audit.capacity import check_capacity, retention


class CapacityAudit(unittest.TestCase):
    def setUp(self):
        def record(kind, **fields):
            return dict(kind=kind, at=11, version=3, target="t", **fields)

        self.rows = [
            record("capacity", purpose="write", turn=0, requested=6, free=2, gap=4, feasible=True,
                   commit=True, cuts=[["@10", 1, 0], ["b", 6, 3]], protected_gap=2),
            record("spare_evict", leaf="@10", count=1),
            record("trim", key="b", purpose="write", before=5, keep=3, origin_version=2),
            record("evict", key="b", before=6, count=3, tier="host", reason="plan"),
            record("capacity_done", purpose="write", requested=6, free=2, gap=4, reclaimed=4, free_after=6),
        ]

    def verify(self, rows):
        holds = {"b": (2, 5)}
        self.assertEqual(list(check_capacity(iter(rows), holds, ("t", "b"))), rows)
        return holds

    def test_trim_only_intersection_and_keep_original_epoch(self):
        self.assertEqual(self.verify(self.rows), {"b": (2, 3)})
        self.rows[0].update(cuts=[["b", 6, 0]], free=0, gap=6, protected_gap=5)
        self.rows[2]["keep"] = 0
        self.rows[3]["count"] = 6
        self.rows[4].update(free=0, gap=6, reclaimed=6)
        self.assertFalse(self.verify([self.rows[0], *self.rows[2:]]))

    def test_trim_cannot_exceed_the_unprotected_shortfall(self):
        self.rows[0]["unprotected"] = 2
        self.verify(self.rows)
        self.rows[0]["unprotected"] = 3
        self.assertRaises(ValueError, self.verify, self.rows)

    def test_preview_and_blocked_commit_have_no_effect(self):
        for commit, feasible in ((False, True), (False, False), (True, False)):
            event = dict(self.rows[0], commit=commit, feasible=feasible, cuts=[], protected_gap=0)
            self.assertEqual(self.verify([event]), {"b": (2, 5)})
            self.assertRaises(ValueError, self.verify, [event, self.rows[2]])
            self.assertRaises(ValueError, self.verify, [event, self.rows[3]])
        start = dict(self.rows[0], requested=1, gap=0, cuts=[], protected_gap=0)
        done = dict(self.rows[-1], requested=1, gap=0, reclaimed=0, free_after=2)
        self.assertEqual(self.verify([start, done]), {"b": (2, 5)})

    def test_invalid_ranges_eligibility_and_receipts(self):
        for i, bad in ((0, dict(protected_gap=3)), (0, dict(free=1)), (0, dict(turn=1)),
                       (0, dict(cuts=[["t", 4, 0]])), (0, dict(cuts=[["b", 6, 3], ["b", 3, 2]])),
                       (0, dict(commit=False)), (0, dict(feasible=False)), (0, dict(purpose="prefetch")),
                       (0, dict(window_ok=False)),
                       (1, dict(count=2)), (2, dict(origin_version=1)), (2, dict(keep=2)),
                       (2, dict(key="t")), (2, dict(purpose="demand")), (3, dict(tier="gpu")),
                       (3, dict(before=5)), (3, dict(count=4)), (4, dict(target="b")),
                       (4, dict(free_after=5)), (4, dict(reclaimed=3))):
            with self.subTest(index=i, bad=bad):
                rows = deepcopy(self.rows)
                rows[i].update(bad)
                self.assertRaises(ValueError, self.verify, rows)
        for i in range(len(self.rows)):
            self.assertRaises(ValueError, self.verify, self.rows[:i] + self.rows[i+1:])
        for kind in ("ready", "admit", "reserve"):
            self.assertRaises(ValueError, self.verify, [dict(kind=kind, key="b")] + self.rows)
        self.assertEqual(self.verify([dict(kind="ready", key="b"), dict(kind="new_miss", key="b")]
                                     + self.rows), {"b": (2, 3)})

    def test_pressure_attribution_keeps_old_progress(self):
        stats: dict = {}
        rows = [dict(kind="decision", at=41_000_000, version=2, reasons=["demand_pressure"]),
                dict(kind="retention", version=2, reason="progress", wanted=3, accepted=0),
                dict(kind="retention", version=2, reason="pinned", wanted=5, accepted=5),
                self.rows[2]]
        list(_pressure(rows, stats))
        self.assertEqual((stats["wanted_pages"], stats["accepted_pages"]), (8, 3))
        self.assertEqual((stats["write_rejected_pages"], stats["demand_rejected_pages"]), (2, 3))
        self.assertEqual((stats["write_trimmed_pages"], stats["demand_trimmed_pages"]), (2, 0))

    def test_exact_renewal_and_trimmed_epoch(self):
        hold = dict(key="b", wanted=3, accepted=3, reason="renewed", version=4, origin_version=2)
        for bad in (dict(version=2), dict(origin_version=3), dict(accepted=0), dict(reason="pinned")):
            self.assertRaises(ValueError, retention, dict(hold, **bad), {"b": (2, 3)}, {"b": 3})
        self.assertRaises(ValueError, retention, hold, {"b": (2, 4)}, {"b": 3})
        holds = self.verify(self.rows)
        retention(hold, holds, {"b": 3})
        self.assertEqual(holds, {"b": (4, 3)})

    def test_new_reservations_need_a_matching_committed_read(self):
        start = dict(self.rows[0], purpose="demand", cuts=[], gap=0, free=6, protected_gap=0)
        done = dict(self.rows[-1], purpose="demand", gap=0, free=6, reclaimed=0)
        reserve = dict(kind="reserve", key="t", count=6, turn=0)
        self.verify([dict(kind="decision", snapshot={}), reserve])  # archived log
        self.assertRaises(ValueError, self.verify, [dict(kind="decision", snapshot={"host_floors": []}), reserve])
        self.verify([start, done, reserve])
        issue = dict(kind="issue", key="t", demand=True)
        self.verify([start, done, reserve, issue])
        self.assertRaises(ValueError, self.verify, [start, done, reserve, dict(issue, demand=False)])
        for bad in (dict(turn=1), dict(count=5), dict(key="b")):
            self.assertRaises(ValueError, self.verify, [start, done, dict(reserve, **bad)])
