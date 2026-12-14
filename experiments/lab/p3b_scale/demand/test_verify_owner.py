"""Adversarial owner log checks without model loading or engine startup."""
from copy import deepcopy
import unittest

from p3b_scale.demand import verify_owner as audit


class RowReuseTest(unittest.TestCase):
    def test_row_reuse_requires_release(self):
        def row(rid):
            return dict(event="p3b_request_rows", at_ns=2000, mode="cpu", request_ids=[rid],
                        host_rows=[7], valid=True, extent=8)

        def release(rid):
            return dict(event="request_kv_released", at_ns=2000, rid=rid)

        events = [row("a"), row("a"), release("a"), row("b"), release("b")]
        self.assertEqual(audit.verify_rows(events, {"a", "b"}, 1)["request_row_checks"], 3)
        for invalid in [events[:-1], events[:2] + events[3:], [dict(row("a"), valid=False)] + events[1:],
                        [dict(row("a"), host_rows=[8])] + events[1:]]:
            with self.assertRaises(ValueError):
                audit.verify_rows(invalid, {"a", "b"}, 1)


class LifetimeTest(unittest.TestCase):
    def test_commit_reply_must_match_even_when_return_races_commit(self):
        wave = dict(policy="Ours", dispatch="demand-v4", page_us=5, control_exceptions=0,
                    inference_queue_count=0, control_queue_count=0)
        commit = dict(event="p3b_allocation", plan_id=1, applied_us=20, active=0, keep_pages=0, targets=1, carried=1)
        engine = [commit, dict(event="p3b_admit", rid="r", sid="salt"),
                  dict(event="p3b_retire", rid="r", sid="salt", remaining=0, issued_pending=0)]
        reply = dict(commit, event="allocation_reply", at_us=21)
        client: list[dict] = [dict(event="tool_wait", sid="s", due_us=19),
                  dict(event="plan", plan_id=1, at_us=18, snapshot_us=15, session_ids=["s"],
                       jobs=[[1, 1, 4, 0]], planning_cap=2, projection=None, keep=[1]),
                  reply, dict(event="request", sid="s", rid="r", actual_lcp_pages=1)]
        audit.audit(wave, client, engine, 2)
        self.assertEqual((wave["owner_commits"], wave["retired"]), (1, 1))
        for field in ("targets", "carried", "applied_us", "keep_pages"):
            altered = deepcopy(client)
            altered[2][field] += 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.audit(wave, altered, engine, 2)

    def test_first_admission_only(self):
        admit = dict(event="p3b_admit", rid="r", sid="s")
        retire = dict(event="p3b_retire", rid="r", sid="s", remaining=0, issued_pending=0)
        self.assertEqual(audit.verify_lifetime([admit, retire, admit], {"r"}), 1)
        stale = dict(event="p3b_allocation", targets=1, carried=1)
        for events in ([admit], [retire, admit], [admit, retire, retire], [admit, admit, retire],
                       [admit, dict(retire, sid="x")], [admit, dict(retire, issued_pending=1)],
                       [admit, retire, stale], [admit, retire, dict(admit, sid="other")]):
            with self.subTest(events=events), self.assertRaises(ValueError):
                audit.verify_lifetime(events, {"r"})


class WindowTest(unittest.TestCase):
    def setUp(self):
        self.wave = dict(policy="Ours", page_us=10)
        self.due = dict(a=111, b=120, c=101)
        self.plan = dict(event="plan", plan_id=1, snapshot_us=90, session_ids=["a", "b", "c"],
                         jobs=[[1, 0, due - 90, 0] for due in self.due.values()], order=[0, 2, 1], delay=[0] * 3)
        self.reply = dict(event="allocation_reply", plan_id=1, at_us=98)
        self.window = dict(event="window_submit", batch_message_id="m", plan_id=1, size=2, limit=4,
                           selected=[0, 1], skipped_indices=[2], skipped=1, decision_us=100, at_us=101,
                           fallback=False, reason="estimated_late", page_us=10)
        self.actions = [dict(event="action_submit", kind="prefetch", batch_message_id="m", message_id=f"m.{i}",
                             action_id=str(i), sid=sid, at_us=115 + i, end_token=64) for i, sid in enumerate("ab")]
        span = dict(status="completed", coverage=dict(component="full", start_token=0, end_token=64),
                    location=dict(tier="host"))
        self.ends = [dict(e, event="action_end", at_us=130, update=dict(status="completed"),
                          public=dict(ready_scope=[span])) for e in reversed(self.actions)]
        self.events = [self.plan, self.reply, self.window, *self.actions, *self.ends]

    def verify(self, events):
        return audit.verify_windows(self.wave, events, self.due, 16)

    def test_submit_race_and_out_of_order_replies(self):
        self.assertEqual(self.verify(self.events), [self.window])
        self.assertEqual(self.wave["window_submitted_at_or_after_due"], 1)

    def test_one_late_fallback(self):
        self.due.update(a=102, b=103)
        w = dict(self.window, selected=[0], skipped_indices=[2, 1], skipped=2, fallback=True, size=1)
        events = [self.plan, self.reply, w, self.actions[0], self.ends[-1]]
        self.assertEqual(self.verify(events), [w])
        w.update(fallback=False)
        with self.assertRaises(ValueError):
            self.verify(events)

    def test_bad_windows_and_unmatched_members(self):
        for changes in (dict(size=1), dict(limit=5), dict(selected=[1, 0]), dict(selected=[0, 0]),
                        dict(skipped_indices=[0]), dict(skipped=0), dict(plan_id=0), dict(fallback=True),
                        dict(decision_us=111), dict(page_us=8), dict(selected=[0, 3])):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.verify([self.plan, self.reply, dict(self.window, **changes), *self.actions, *self.ends])
        for malformed in (self.events[3:], self.events[:-1], self.events + self.events,
                          self.events[:3] + self.actions[::-1] + self.ends,
                          self.events[:4] + self.ends, self.events + self.actions,
                          self.events[:3] + [dict(self.actions[0], batch_message_id=None)] + self.events[4:]):
            with self.assertRaises(ValueError):
                self.verify(malformed)

    def test_fifo_single_submit_and_full_host_evidence(self):
        self.wave["policy"] = "CacheWise"
        with self.assertRaises(ValueError):
            self.verify(self.events)
        single: list[dict] = [dict(e, action_id=None, batch_message_id=None) for e in (self.actions[0], self.ends[-1])]
        self.assertEqual(self.verify(single), [])
        for field, value in (("location", {"tier": "device"}), ("status", "running"),
                             ("coverage", dict(component="full", start_token=1, end_token=64))):
            bad = deepcopy(single)
            bad[1]["public"]["ready_scope"][0][field] = value
            with self.assertRaisesRegex(ValueError, "full host"):
                self.verify(bad)
        single[-1]["public"] = None
        with self.assertRaisesRegex(ValueError, "full host"):
            self.verify(single)
        single[-1]["update"] = dict(status="deferred")
        self.assertEqual(self.verify(single), [])

    def test_flight_fifo_uses_native_single_receipts_only(self):
        single = [dict(e, action_id=None, batch_message_id=None) for e in (self.actions[0], self.ends[-1])]
        single[-1]["update"] = dict(status="completed", quiescent=True)
        for policy in ("A", "TripleKV-Oracle", "CacheWise"):
            self.wave.update(policy=policy, dispatch="demand-v4", flight_limit=4)
            events = [] if policy == "A" else single
            self.assertEqual(audit.registry_acks(events, 4, native_fifo=True), {})
            self.assertEqual(self.verify(events), [])
            self.assertEqual(self.wave["peak_hints"], int(policy != "A"))
            with self.assertRaisesRegex(ValueError, "registry"):
                audit.registry_acks([*events, dict(event="registry_ack_start", batch_message_id="m")],
                                    4, native_fifo=True)
        with self.assertRaisesRegex(ValueError, "Invalid registry terminal"):
            audit.registry_acks(single, 4)
        with self.assertRaisesRegex(ValueError, "Nonterminal"):
            self.verify([single[0], dict(single[1], update=dict(status="running", quiescent=True))])
        with self.assertRaisesRegex(ValueError, "FIFO"):
            self.verify([single[0], dict(single[0], message_id="second"), single[1]])
        self.wave["policy"] = "A"
        with self.assertRaisesRegex(ValueError, "FIFO"):
            self.verify(single)


class ReleaseTest(unittest.TestCase):
    def test_physical_release_and_atomic_rejection(self):
        wave = dict(policy="Ours", dispatch="demand-v3", control_exceptions=0)
        victim = dict(sid="s", start_token=64, end_token=128, protected_pages=0, predecessor_pages=0)
        release = dict(event="p3b_host_evict", kind="prefetch", rank=4, free_before=1, free_after=3,
                       requested_pages=3, shortfall_pages=2, freed_pages=2, cuts=1, strict=True,
                       denied=False, fallback=False, protected_pages=0, predecessor_pages=0,
                       victims=[victim, dict(victim, start_token=0, end_token=64)])
        denied = dict(release, free_after=1, freed_pages=0, cuts=0, denied=True, victims=[])
        audit.audit(wave, [], [release, denied], 3)
        self.assertEqual((wave["freed_pages"], wave["denied_hints"]), (2, 1))
        for changes in (dict(free_after=2), dict(free_before=-1), dict(requested_pages=2), dict(cuts=3),
                        dict(victims=[victim, victim]), dict(denied=True), dict(fallback=True),
                        dict(victims=[dict(victim, end_token=192, protected_pages=1)])):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                audit.audit(wave, [], [dict(release, **changes)], 3)
        with self.assertRaises(ValueError):
            audit.audit(wave, [], [dict(denied, denied=False)], 3)
