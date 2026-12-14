"""Regression tests for plan, submit, terminal reply and tier attribution."""
import unittest
from unittest.mock import Mock, patch

from p3b_scale import effective


def wave():
    def event(name, when, **values):
        return dict(event=name, at_us=when, **values)

    def plan(number, when):
        return event("plan", when, plan_id=number, jobs=[[4, 2, 60 - when, 3], [1, 0, 90 - when, 3]],
                     order=[0, 1], keep=[1, 0], session_ids=["s", "t"], free=1, projection=None)

    return [
        event("tool_wait", 10, sid="s", start_us=10, due_us=60),
        event("tool_wait", 10, sid="t", start_us=10, due_us=90),
        event("snapshot", 12), plan(1, 15), event("snapshot", 16), plan(2, 17),
        event("read_intent", 18, sid="s", plan_id=1, end_token=320, count=2, start_page=3),
        event("action_submit", 20, kind="prefetch", sid="s", message_id="r", end_token=320, details={}),
        event("pin_intent", 21, sid="s", plan_id=2, end_token=128, claim_id="c"),
        event("action_submit", 22, kind="pin", sid="s", message_id="a", end_token=128,
              details=dict(mode="acquire", claim_id="c")),
        event("action_end", 30, kind="pin", sid="s", message_id="a", update={"status": "completed"}),
        event("action_end", 61, kind="prefetch", sid="s", message_id="r", update={"status": "completed"},
              public={"ready_scope": [{"coverage": {"start_token": 0, "end_token": 320}}]}),
        event("action_submit", 65, kind="pin", sid="s", message_id="b", end_token=128,
              details=dict(mode="release", claim_id="c")),
        event("action_end", 70, kind="pin", sid="s", message_id="b",
              update={"status": "completed", "completed_steps": ["protection_expired"]}),
        event("request", 75, sid="s", rid="one", actual_lcp_pages=5, due_us=60, sent_us=62, first_us=70,
              last_us=75, meta={"cached_tokens": 320, "cached_tokens_details": dict(device=64, host=256, storage=0)}),
        event("request", 120, sid="t", rid="two", actual_lcp_pages=1, due_us=90, sent_us=90, first_us=105,
              last_us=120, meta={"cached_tokens": 0, "cached_tokens_details": None}),
    ]


class ExecutionAudit(unittest.TestCase):
    def test_retry_requires_a_quiescent_missing_claim_with_identical_scope(self):
        events = wave()
        events[8:8] = [dict(events[8], at_us=18), dict(events[9], message_id="miss", at_us=19),
                       dict(events[10], message_id="miss", at_us=20,
                            update=dict(status="missing", quiescent=True, completed_steps=[]))]
        summary, _, actions = effective.audit(events, {}, batch=16)
        self.assertEqual((summary["pin_missing"], summary["pin_completed"], summary["release_completed"]),
                         (1, 1, 1))
        self.assertEqual(len(actions), 4)
        invalid_replies: list[dict] = [dict(status="completed"), dict(status="failed"), dict(quiescent=False),
                                      dict(completed_steps=["protected"])]
        for change in invalid_replies:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "Duplicate"):
                invalid = events.copy()
                invalid[10] = dict(events[10], update={**events[10]["update"], **change})
                effective.audit(invalid, {}, batch=16)
        for invalid in (events[:10] + events[11:], events[:11] + [dict(events[11], plan_id=1)] + events[12:],
                        events[:12] + [dict(events[12], details=dict(events[12]["details"], priority=1))] + events[13:]):
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                effective.audit(invalid, {}, batch=16)

    def test_actual_read_distinct_states_and_own_deadline(self):
        summary, sessions, actions = effective.audit(wave(), {"one": 3, "two": 5}, batch=16)
        self.assertEqual(summary["second_snapshot_us"], 6)
        self.assertEqual(summary["p90_due_us"], 80)
        self.assertEqual(summary["plans90"], 2)
        self.assertEqual(summary["distinct_multi90"], 1)
        self.assertEqual(summary["read_plans90"], 1)
        self.assertEqual(summary["prefetch_completed90"], 1)
        self.assertEqual(summary["prefetch_completed_by_due"], 0)
        self.assertEqual(summary["prefetch_completed_by_sent"], 1)
        self.assertEqual(summary["release_expired"], 1)
        self.assertEqual(summary["sum_queue_us"], 8)
        self.assertEqual(summary["sum_return_first_us"], 25)
        self.assertEqual(summary["sum_return_end_us"], 45)
        self.assertEqual([r["plan_id"] for r in actions], [1, 2, 2])
        self.assertEqual(actions[0]["submitted_extra_pages"], 2)
        self.assertEqual(actions[0]["ready_prefix_pages"], 5)
        self.assertEqual(sessions[0]["read_extra_pages"], 2)
        self.assertEqual(sessions[0]["storage_tokens"], 0)
        self.assertIsNone(sessions[1]["storage_tokens"])

    def test_legacy_pin_missing_and_no_reply(self):
        events = [e for e in wave() if not e["event"].endswith("_intent")
                  and e.get("message_id") != "b" and not (e.get("message_id") == "r" and e["event"] == "action_end")]
        for e in events:
            e.pop("plan_id", None)
            if e["event"] == "action_end":
                e["update"]["status"] = "missing"
        summary, _, actions = effective.audit(events, {}, batch=16)
        self.assertEqual(summary["pin_missing"], 1)
        self.assertEqual(summary["unanswered"], 1)
        self.assertEqual(summary["prefetch_completed90"], 0)
        self.assertEqual(actions[0]["plan_id"], 2)
        self.assertIsNone(summary["sum_queue_us"])

    def test_reused_hot_plan_is_rechecked(self):
        design = dict(row=dict(policy="Ours", planner_sha256=effective.report.lab.sources("Ours", None)),
                      config=dict(page_us=5))
        initial = dict(event="plan", plan_id=1, session_ids=["x", "y"], jobs=[[4, 4, 40, 3], [1, 1, 25, 3]],
                       free=3, projection=None, order=[1, 0], keep=[4, 1], delay=[0, 0])
        event = dict(event="hot_reuse", plan_id=1, session_ids=["x", "y"], jobs=[[4, 4, 30, 3], [1, 1, 15, 3]],
                     free=3, priority=[])
        self.assertEqual(effective.verify_reuse([initial, event], design, 8), 1)
        planner = Mock(wraps=effective.report.replay_planner(design["row"]))
        with patch.object(effective.report, "replay_planner", return_value=planner):
            self.assertEqual(effective.verify_reuse([dict(initial, planning_cap=6), event], design, 8), 1)
            self.assertEqual(planner.call_args.args[1], 6)
        invalid: list[dict] = [dict(plan_id=2), dict(free=4), dict(jobs=[[4, 3, 30, 3], [1, 1, 15, 3]]),
                               dict(jobs=[[4, 4, 2, 3], [1, 1, 15, 3]])]
        for changes in invalid:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                effective.verify_reuse([initial, {**event, **changes}], design, 8)

    def test_lane_rejects_lost_terminal_and_leaked_claim(self):
        events = wave()
        for e in events:
            if e["event"] == "action_end":
                e["update"]["quiescent"] = True
        effective.check_lane(events)
        for bad in (events[:12], events + [dict(event="control_timeout")],
                    events[:8] + [{**events[7], "message_id": "overlap"}] + events[8:],
                    events[:9] + events[11:]):
            with self.assertRaises(ValueError):
                effective.check_lane(bad)

    def test_only_a_declared_v3_window_can_have_multiple_outstanding_hints(self):
        design = dict(dispatch="demand-v3")

        def batch(msg, size):
            begin = dict(event="window_submit", batch_message_id=msg, size=size, limit=4)
            submits = [dict(event="action_submit", kind="prefetch", batch_message_id=msg,
                            action_id=str(j), message_id=f"{msg}.{j}", sid=f"s{j}") for j in range(size)]
            ends = [dict(e, event="action_end", update=dict(quiescent=True, status="completed"))
                    for e in reversed(submits)]
            return [begin, *submits, *ends]

        one = batch("m", 4)
        two = batch("n", 2)
        effective.check_lane(one + two, design)
        for old in (None, dict(dispatch="demand-v2")):
            with self.assertRaises(ValueError):
                effective.check_lane(one, old)
        for invalid in (batch("m", 0), batch("m", 5), one + one, one[:-1], one[1:], one[:3] + two + one[3:],
                        one[:2] + [dict(one[2], sid="s0")] + one[3:],
                        one[:2] + [dict(one[2], batch_message_id="bad")] + one[3:],
                        one[:-1] + [dict(one[-1], action_id="other")],
                        one[:-1] + [dict(one[-1], update=dict(quiescent=True, status="queued"))]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                effective.check_lane(invalid, design)

        # FIFO projections still submit a single operation on v3.
        serial = [dict(event=kind, kind="prefetch", message_id="solo", sid="other",
                       update=dict(quiescent=True, status="completed")) for kind in ("action_submit", "action_end")]
        effective.check_lane(serial + one + serial, design)
        with self.assertRaises(ValueError):
            effective.check_lane(one[:2] + serial + one[2:], design)

    def test_malformed_log_rejected(self):
        for index, key, value in ((6, "plan_id", 99), (6, "count", 1), (6, "start_page", 2),
                                  (7, "end_token", 256), (11, "sid", "t"),
                                  (12, "sid", "t"), (14, "actual_lcp_pages", 3)):
            events = wave()
            events[index][key] = value
            with self.subTest(index=index), self.assertRaises(ValueError):
                effective.audit(events, {}, batch=16)

    def test_repeated_target_is_not_a_new_session(self):
        events = wave()
        events[8:8] = [dict(events[6], at_us=20), dict(events[7], at_us=20, message_id="retry")]
        summary, _, _ = effective.audit(events, {}, batch=16)
        self.assertEqual(summary["prefetch_submitted90"], 2)
        self.assertEqual(summary["prefetch_sessions90"], 1)
        self.assertEqual(summary["read_plans90"], 1)

    def test_partial_reply_and_fifo_mismatch(self):
        events = wave()
        events[11]["public"]["ready_scope"][0]["coverage"]["end_token"] -= 64
        with self.assertRaisesRegex(ValueError, "coverage"):
            effective.audit(events, {}, batch=16)
        events = wave()
        events[3]["projection"] = {"target": [1, 1], "priority": [1, 0]}
        with self.assertRaisesRegex(ValueError, "FIFO"):
            effective.audit(events, {}, batch=16)

    def test_on_time_control_reply_and_actual_hit_are_distinct(self):
        events = wave()
        events[11]["at_us"] = 38
        summary, _, _ = effective.audit(events, {}, batch=16)
        self.assertEqual((summary["sessions_on_time90"], summary["on_time_full_no_storage90"]), (1, 1))
        events[14]["meta"]["cached_tokens_details"].update(host=0, storage=256)
        summary, _, _ = effective.audit(events, {}, batch=16)
        self.assertEqual((summary["sessions_on_time90"], summary["on_time_full_no_storage90"]), (1, 0))

