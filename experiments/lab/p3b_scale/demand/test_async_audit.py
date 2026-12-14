"""Sliding prefetch auditing, independent of a live server or GPU."""
import unittest

from p3b_scale import effective
from p3b_scale.demand.verify_owner import verify_windows


def plan(pid, sids="abcde", order=None):
    return [dict(event="plan", plan_id=pid, session_ids=list(sids), snapshot_us=90,
                 jobs=[[1, 0, 110, 1] for _ in sids], delay=[0] * len(sids),
                 order=order or list(range(len(sids)))),
            dict(event="allocation_reply", plan_id=pid, at_us=98)]


def hint(pid, slot, sid, j, order=None):
    msg = f"plan-{pid}-{slot}"
    window = dict(event="window_submit", batch_message_id=msg, plan_id=pid, size=1, limit=4,
                  selected=[j], skipped_indices=[], skipped=0, decision_us=100, at_us=101,
                  fallback=False, reason="", page_us=10, slot=slot, full_order=order or list(range(5)))
    intent = dict(event="read_intent", sid=sid, plan_id=pid, at_us=102, end_token=64, count=1, start_page=0)
    submit = dict(event="action_submit", kind="prefetch", batch_message_id=msg, message_id=msg + ".0",
                  action_id="0", sid=sid, at_us=103, end_token=64, details={})
    span = dict(status="completed", coverage=dict(component="full", start_token=0, end_token=64),
                location=dict(tier="host"))
    end = dict(submit, event="action_end", at_us=104, update=dict(status="completed", quiescent=True),
               public=dict(ready_scope=[span]))
    return [window, intent, submit], end


class SlidingAuditTest(unittest.TestCase):
    def setUp(self):
        self.wave = dict(policy="Ours", dispatch="demand-v4", page_us=10, flight_limit=4)
        self.due = dict.fromkeys("abcdefg", 200)
        self.actions = [hint(1, i, sid, i) for i, sid in enumerate("abcde")]

    def lane(self, events):
        effective.check_lane(events, dict(self.wave, row=dict(policy=self.wave["policy"])))

    def windows(self, events):
        return verify_windows(self.wave, events, self.due, 16)

    def test_rolling_refill_and_out_of_order_replies(self):
        events = plan(1)
        for submitted, _ in self.actions[:4]:
            events.extend(submitted)
        receipt = self.actions[2][1]
        events.append(dict(receipt, update=dict(status="deferred", quiescent=True), public=None))
        extra, end = hint(2, 0, "e", 4)
        events.extend([*plan(2), *extra, end, *(self.actions[i][1] for i in (1, 3, 0))])
        self.lane(events)
        self.assertEqual(len(self.windows(events)), 5)
        self.assertEqual(self.wave["peak_hints"], 4)
        for field, value in (("flight_limit", None), ("dispatch", "demand-v3"), ("policy", "CacheWise")):
            for audit in (self.windows, self.lane):
                self.wave.update(flight_limit=4, dispatch="demand-v4", policy="Ours")
                self.wave[field] = value
                with self.subTest(field=field, audit=audit), self.assertRaises(ValueError):
                    audit(events)

    def test_order_uses_mdd_opening_then_stable_append(self):
        self.wave["policy"] = "MDD-Base"
        events = plan(1, "abc", [1, 0, 2]) + plan(2, "gfba")
        order = [2, 3, 0, 1]
        for slot, j in enumerate(order):
            submitted, end = hint(2, slot, "gfba"[j], j, order)
            events.extend([*submitted, end])
        self.lane(events)
        self.assertEqual(len(self.windows(events)), 4)
        events[4]["full_order"] = list(range(4))
        with self.assertRaises(ValueError):
            self.windows(events)

    def test_limit_same_session_and_terminal_checks(self):
        submitted, end = self.actions[0]
        repeat, repeated_end = hint(2, 0, "a", 0)
        five = plan(1) + [e for entries, _ in self.actions for e in entries] + [e for _, e in self.actions]
        overlap = [*plan(1), *submitted, *plan(2), *repeat, end, repeated_end]
        one = plan(1) + submitted
        for events in (five, overlap, one, one + [dict(end, update=dict(status="completed", quiescent=False))],
                       one + [dict(end, update=dict(status="queued", quiescent=True))], one + [end, end]):
            for audit in (self.windows, self.lane):
                with self.subTest(audit=audit), self.assertRaises(ValueError):
                    audit(events)

    def test_slot_order_intent_coverage_and_deadline(self):
        first, reply = self.actions[1]
        first = [dict(first[0], slot=0), *first[1:]]
        reverse, end = hint(1, 1, "a", 0)
        events = plan(1) + first
        for bad in (events + [*reverse, end, reply], events + [dict(reply, public=None)],
                    [*plan(1), first[0], first[2], reply],
                    [*plan(1), dict(first[0], slot=1), *first[1:], reply]):
            with self.assertRaises(ValueError):
                self.windows(bad)
        self.due["b"] = 105
        with self.assertRaises(ValueError):
            self.windows(events + [reply])
        first[0].update(fallback=True, reason="estimated_late")
        self.assertEqual(len(self.windows(plan(1) + first + [reply])), 1)
