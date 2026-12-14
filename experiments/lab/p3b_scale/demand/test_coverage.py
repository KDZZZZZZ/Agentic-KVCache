"""Checks for independently timed transfer, control and inference observations."""
from itertools import permutations, product
import json
import unittest

from p3b_scale.demand import coverage


def fixture():
    wave = dict(run_id="wave", design_key="k", dispatch="demand-v2", policy="Ours", n=2,
                page_us=10, warm_missing=1, prefetch_submitted=1)
    sessions = [dict(session=i, due_us=50, prefix_pages=2, warm_missing_pages=2 if i == 0 else 0,
                     storage_tokens="0", cached_tokens=128, prefetch_completed_by_due="True")
                for i in range(2)]
    reads = [dict(session="0", speculative="True", issue_us="16", end_us="49",
                  issued_pages=2, completed_pages=2)]
    ready = dict(coverage=dict(component="full", start_token=0, end_token=128),
                 status="completed", location=dict(tier="host"))
    client = [dict(event="tool_wait", sid=sid, start_us=100, due_us=150) for sid in ("cold", "hot")]
    client.extend([dict(event="plan", plan_id=1, at_us=112, duration_us=8, session_ids=["cold", "hot"]),
                   dict(event="read_intent", plan_id=1, sid="cold"),
                   dict(event="action_submit", sid="cold", kind="prefetch", message_id="m",
                        at_us=115, end_token=128),
                   dict(event="action_end", sid="cold", kind="prefetch", message_id="m", at_us=150,
                        update=dict(status="completed", quiescent=True), public=dict(ready_scope=[ready]))])
    return wave, sessions, reads, client


class CoverageTest(unittest.TestCase):
    def test_each_cold_session_has_one_deadline_milestone(self):
        for issued, start, end, label in (
            ("51", "52", "56", "submitted_not_issued"),
            ("16", "", "", "issued_not_started"),
            ("16", "51", "55", "issued_not_started"),
            ("16", "18", "55", "started_incomplete"),
            ("16", "18", "50", "transferred_unconfirmed"),
        ):
            args = fixture()
            args[2][0].update(issue_us=issued, start_us=start, end_us=end)
            args[3][-1]["at_us"] = 160
            args[1][0]["prefetch_completed_by_due"] = "False"
            out = coverage.summarize(*args)
            self.assertEqual(out["due_" + label], 1)
            self.assertEqual(json.loads(out["cold_milestones"]), {"0": label})
            self.assertEqual(sum(v for k, v in out.items() if k.startswith("due_")), 1)

    def test_ideal_against_exhaustive_search(self):
        for costs in product((1, 3, 5), repeat=4):
            jobs = list(zip([2, 3, 6, 8], costs))
            for start in (0, 2):
                optimum = 0
                for order in permutations(jobs):
                    elapsed = start
                    for i, (due, cost) in enumerate(order):
                        elapsed += cost
                        if elapsed > due:
                            break
                        optimum = max(optimum, i + 1)
                self.assertEqual(coverage.ideal_count(jobs, start), optimum)

    def test_timely_reply_at_boundary(self):
        row = coverage.summarize(*fixture())
        self.assertEqual(row["first_plan_start_us"], 4)
        self.assertEqual(row["first_plan_missing"], 1)
        self.assertEqual(row["first_plan_submitted"], 1)
        self.assertEqual(row["timely_reply_pct"], 100)
        self.assertEqual(row["timely_host_confirmed"], 1)
        self.assertEqual(json.loads(row["cold_milestones"]), {"0": "confirmed"})
        self.assertEqual(row["timely_confirmed_and_hit"], 1)

    def test_delayed_reply_cannot_date_publication(self):
        args = fixture()
        args[3][-1]["at_us"] = 160
        args[1][0]["prefetch_completed_by_due"] = "False"
        row = coverage.summarize(*args)
        self.assertEqual(row["timely_full_transfer"], 1)
        self.assertEqual(row["timely_reply"], 0)
        self.assertEqual(row["timely_host_confirmed"], 0)
        self.assertEqual(row["resume_full_no_storage"], 1)

    def test_partial_or_demand_io_and_scope_holes(self):
        for change in [dict(speculative="False"), dict(completed_pages=1), dict(end_us="51")]:
            args = fixture()
            args[2][0].update(change)
            args[3][-1]["public"]["ready_scope"][0]["coverage"]["start_token"] = 64
            args[1][0]["storage_tokens"] = ""
            row = coverage.summarize(*args)
            self.assertEqual(row["timely_full_transfer"], 0)
            self.assertEqual(row["timely_reply"], 1)
            self.assertEqual(row["timely_host_confirmed"], 0)
            self.assertEqual(row["resume_full_no_storage"], 0)
            self.assertEqual(row["no_tier_report"], 1)

    def test_missing_sessions_only_and_no_attempts(self):
        wave, sessions, reads, client = fixture()
        wave.update(prefetch_submitted=0, warm_missing=0)
        sessions[0]["warm_missing_pages"] = 0
        row = coverage.summarize(wave, sessions, [], client[:2])
        self.assertEqual(row["timely_reply"], 0)
        self.assertIsNone(row["timely_reply_pct"])
        self.assertIsNone(row["first_submit_us"])

    def test_detect_disagreement(self):
        args = fixture()
        args[1][0]["prefetch_completed_by_due"] = "False"
        with self.assertRaisesRegex(ValueError, "disagrees"):
            coverage.summarize(*args)
