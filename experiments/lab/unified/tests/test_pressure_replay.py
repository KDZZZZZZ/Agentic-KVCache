import unittest

from unified.audit.pressure_replay import propose, replay
from unified.core.state import RequestState, Reservation, Snapshot, TierState


class PressureReplay(unittest.TestCase):
    def setUp(self):
        rows = (RequestState("target", 4, 10, 1), RequestState("ready", 3, 8, 1, host=3, host_locked=3),
                RequestState("fixed", 1, 30, 1, host=1, host_locked=1),
                RequestState("p", 4, 20, 1, host=4, host_locked=3, gpu=1),
                RequestState("idle", 1, 0, 1, host=1, phase="idle"))
        self.s = Snapshot(10, 2, rows, TierState(4, 1, 0, 0), TierState(10, 9, 7, 2),
                          TierState(13, 13, 0, 0), 1, 4, (),
                          (Reservation("p", 3, 1, "retention"), Reservation("ready", 3, 1, "retention")))
        self.plan = dict(eviction_priority=["ready", "target", "fixed", "p"],
                         retention=dict(ready=3, target=0, fixed=1, p=3))
        self.rows = [
            dict(kind="defer", version=1, at=10, key="target", needed=4, free=1, reason="capacity"),
            dict(kind="decision", version=2, at=10, reasons=["demand_pressure"],
                 snapshot=self.s.encode(), plan=self.plan),
            *(dict(kind="retention", version=2, at=10, key=k, wanted=n, accepted=0, reason=why)
              for k, n, why in [("ready", 3, "progress"), ("p", 3, "progress"), ("fixed", 1, "unsafe_split")]),
            dict(kind="evict", version=2, at=10, key="p", tier="host", target="target", before=4, count=3),
            dict(kind="issue", version=2, at=10, key="target", demand=True, count=4),
        ]

    def test_no_ready_or_native_lock_relief(self):
        cuts = propose(self.s, self.plan, "target", 3)
        self.assertEqual({c.key for c in cuts}, {"idle", "p"})
        self.assertEqual(sum(c.end - c.keep for c in cuts), 3)
        self.assertIsNone(propose(self.s, self.plan, "target", 5))

    def test_protected_intersection_and_prior_only_proposal(self):
        r = replay(self.rows)
        self.assertEqual((r["same_tick"], r["gap_pages"], r["denied_pages"]), (1, 3, 6))
        self.assertEqual((r["ready_events"], r["ready_requests"], r["ready_pages"]), (1, 1, 3))
        self.assertEqual((r["actual_protected"], r["model_feasible"], r["model_protected"]), (2, 1, 1))

    def test_no_credit_for_late_wrong_key_or_prefetch(self):
        for override in (dict(at=11), dict(key="p"), dict(demand=False)):
            r = replay([*self.rows[:-1], dict(self.rows[-1], **override)])
            self.assertEqual((r["pressure"], r["same_tick"], r["denied_pages"]), (1, 0, 0))
