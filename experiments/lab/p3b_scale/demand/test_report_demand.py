"""Offline, single-owner fixtures. No model or GPU needed."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from p3b_scale.demand import report_demand as audit  # noqa: E402


def fixture():
    client: list[dict] = [dict(event="discovery", context=dict(namespace="fixture"))]
    engine: list[dict] = []
    policy = "MDD-Base"
    engine.append(dict(event="p3b_dispatch_ready", at_ns=300, policy=policy))
    for i in range(2):
        identity = dict(rid=f"r{i}", sid=f"s{i}")
        client.append(dict(event="tool_wait", sid=identity["sid"], start_us=1))
        client.append(dict(event="request", sent_us=2, last_us=25, **identity))
        engine.extend([
            dict(event="p3b_enqueue", at_ns=3001, entry_ns=3000, **identity),
            dict(event="p3b_gate", at_ns=4001, observed_ns=4000, ready=False, **identity),
            dict(event="p3b_gate", at_ns=9001, observed_ns=9000, ready=True, **identity),
            dict(event="p3b_admit", at_ns=11001, admit_ns=11000, **identity)])
    engine.append(dict(event="p3b_rank", epoch=1, policy=policy, ids=[20, 21], sids=["s0", "s1"],
                       jobs=[[8, 0, 0, 30], [1, 0, 0, 30]], capacity=12, delta=4,
                       order=[1, 0], residual_only=[], elapsed_ns=200, at_ns=5000))
    for i, pages in [(1, 1), (0, 8)]:
        ident = dict(op_id=20+i, rid="internal" if i else "r0", sid=f"s{i}")
        engine.append(dict(event="p3b_issue", at_ns=6000-i, pages=pages, epoch=1, speculative=False,
                           demand_rids=[f"r{i}"], **ident))
        for offset in range(0, pages, 4):
            start = 7000 - i*500 + offset*100
            engine.extend(dict(event="file_read", at_ns=start+j+1, op_id=20+i) for j in range(min(4, pages)))
            engine.append(dict(event="p3b_read", start_ns=start, end_ns=start+100, at_ns=start+110,
                               pages=min(4, pages), completed=min(4, pages), offset_pages=offset, **ident))
    engine.append(dict(event="p3b_admission_order", at_ns=9500, policy=policy,
                       before=["r0", "r1"], after=["r1", "r0"]))
    wave = dict(run_id="trial", design_key="key", dispatch="demand-v1", n=2, policy=policy,
                service_us_by_bucket="[30,null,null]", page_us=4, lane_error="")
    for event in engine:
        if "sid" in event:
            event["sid"] = audit.cache_salt("fixture", event["sid"])
        if "sids" in event:
            event["sids"] = [audit.cache_salt("fixture", s) for s in event["sids"]]
    return client, sorted(engine, key=lambda e: e["at_ns"]), wave, [dict(session=i) for i in range(2)], 12


class DemandTest(unittest.TestCase):
    def test_io_barriers_and_observed_process_counts(self):
        def sample(t, v):
            values = dict.fromkeys(("read_bytes", "write_bytes", "read_chars", "write_chars",
                                    "read_count", "write_count"), v)
            return dict(at_ns=t, owner="server", values={"server": values})

        snapshots = [sample(1, 5), sample(200, 20), sample(6000, 42)]
        raw = dict(run="id", observer="hash", snapshots=snapshots)
        client = [dict(event="tool_wait", start_us=1), dict(event="request", last_us=5)]
        wave = dict(run_id="id", process_read_bytes_after_prime=22)
        audit.process_metrics(wave, raw, "hash", client)
        self.assertEqual(wave["process_write_bytes_prime"], 15)
        self.assertEqual(wave["process_write_bytes_after_prime"], 22)
        with self.assertRaises(ValueError):
            audit.process_metrics(dict(wave, process_read_bytes_after_prime=20), raw, "hash", client)
        with self.assertRaises(ValueError):
            audit.process_metrics(wave, raw, "other", client)
        snapshots.insert(1, sample(100, 11))
        client.append(dict(event="warm_pending", at_us=0))
        audit.process_metrics(wave, raw, "hash", client)
        self.assertEqual(wave["process_prime_probes"], 2)
        self.assertEqual(wave["process_write_bytes_after_prime"], 22)
        snapshots[1]["at_ns"] = 2000
        with self.assertRaises(ValueError):
            audit.process_metrics(wave, raw, "hash", client)

    def test_retired_rank_does_not_get_credit(self):
        args = fixture()
        next(e for e in args[1] if e["event"] == "p3b_issue")["epoch"] = 0
        _, ranks = audit.audit(*args)
        self.assertFalse(ranks[0]["read_head_applied"])
        self.assertEqual(args[2]["previously_ranked_unranked_issues"], 1)

    def test_backend_requires_both_ends_and_independent_replay(self):
        config = dict(inference_limit=264, control_limit=520, aiohttp_version="test")
        wave = dict(config, policy="Ours", p1_status="verified")
        design = dict(config, source=dict(rust=dict(library="digest")))
        plan = dict(event="plan", planner="rust")
        ready = dict(event="p3b_dispatch_ready", rust_sha256="digest")
        audit.check_backend(design, wave, [plan], [ready])
        self.assertEqual(wave["planner_backend"], "rust")
        for rec, call, hook in [(wave, plan, dict(ready, rust_sha256="other")),
                                (wave, dict(plan, planner="python"), ready),
                                (dict(wave, p1_status="unverified"), plan, ready),
                                (dict(wave, inference_limit=100), plan, ready)]:
            with self.assertRaises(ValueError):
                audit.check_backend(design, rec, [call], [hook])

    def test_native_admission_requires_isolated_runtime_and_no_reorders(self):
        config = dict(inference_limit=264, control_limit=520, aiohttp_version="test")
        wave = dict(config, policy="Ours", p1_status="verified", admission_changes=0)
        design = dict(config, source=dict(native_admission=dict(inputs=dict(driver="test"))),
                      native_admission="test")
        ready = dict(event="p3b_dispatch_ready", native_admission=True)
        audit.check_backend(design, wave, [], [ready])
        for variant, record, hook in [
            (design, dict(wave, admission_changes=1), ready),
            (design, wave, dict(ready, native_admission=False)),
            (dict(design, native_admission="other"), wave, ready),
            (dict(config, source={}), wave, ready),
        ]:
            with self.assertRaisesRegex(ValueError, "admission"):
                audit.check_backend(variant, record, [], [hook])

    def test_policy_replay(self):
        rank = next(e for e in fixture()[1] if e["event"] == "p3b_rank")
        for policy in ["Ours", "MDD-Base", "A", "TripleKV-Oracle", "CacheWise"]:
            rank.update(policy="A" if policy == "CacheWise" else policy,
                        order=[0, 1] if policy in audit.FIFO else [1, 0])
            audit.replay(rank, policy, 4)
            with self.assertRaisesRegex(ValueError, "diverged"):
                audit.replay(dict(rank, order=rank["order"][::-1]), policy, 4)
        with self.assertRaisesRegex(ValueError, "Invalid demand snapshot"):
            audit.replay(dict(rank, policy="Ours"), "CacheWise", 4)

    def test_same_snapshot_divergence(self):
        rank = next(e for e in fixture()[1] if e["event"] == "p3b_rank")
        rank.update(jobs=[[9, 5, 0, 30], [4, 0, 0, 30]], capacity=10, order=[0, 1], residual_only=[21])
        result = audit.replay(rank, "MDD-Base", 4)
        for key in ("ours_mdd_head_diff", "ours_mdd_order_diff", "has_hot", "has_residual_only", "over_capacity"):
            self.assertTrue(result[key])
        rank.update(jobs=[[9, 5, 0, 30], [3, 0, 0, 30], [4, 0, 0, 30]],
                    ids=[20, 21, 22], sids=["a", "b", "c"], order=[1, 0, 2])
        result = audit.replay(rank, "MDD-Base", 4)
        self.assertFalse(result["ours_mdd_head_diff"])
        self.assertTrue(result["ours_mdd_order_diff"])

    def test_measured(self):
        args = fixture()
        reads, ranks = audit.audit(*args)
        wave, sessions = args[2:4]
        self.assertEqual([r["batches"] for r in reads], [1, 2])
        self.assertTrue(ranks[0]["read_head_applied"])
        self.assertEqual(wave["sum_completed_pages"], 9)
        for key in ("ours_mdd_head_diff", "ours_mdd_order_diff", "has_hot", "has_residual_only", "over_capacity"):
            self.assertEqual(wave[key], 0)
            self.assertFalse(ranks[0][key])
        self.assertEqual(wave["ranked_demand_pct"], 100)
        self.assertEqual(wave["admission_changes"], 1)
        self.assertEqual(wave["peak_queued"], 2)
        self.assertEqual(wave["peak_gate_blocked"], 2)
        self.assertEqual(audit.peak([(1, 3), (3, 7), (5, 5)]), 1)
        self.assertEqual(sessions[1]["gate_blocked_us"], 5)
        self.assertEqual(sessions[1]["queue_other_us"], 3)

    def test_skipped_head(self):
        args = fixture()
        args[1][:] = [e for e in args[1] if e.get("op_id") != 21]
        audit.audit(*args)
        self.assertEqual(args[2]["planned_head_changed"], 1)
        self.assertEqual(args[2]["skipped_head"], 1)
        self.assertEqual(args[2]["applied_head"], 0)

    def test_cancelled_head_is_not_a_physical_read(self):
        args = fixture()
        args[1][:] = [e for e in args[1] if e.get("op_id") != 21 or e["event"] == "p3b_issue"]
        audit.audit(*args)
        self.assertEqual(args[2]["issues_without_read"], 1)
        self.assertEqual(args[2]["applied_head"], 1)
        self.assertEqual(args[2]["read_head_applied"], 0)

    def test_bad_namespace(self):
        args = fixture()
        args[0][0]["context"]["namespace"] = "different"
        with self.assertRaisesRegex(ValueError, "session mismatch"):
            audit.audit(*args)

    def test_requeues_and_gate_transitions(self):
        request = dict(sid="s", sent_us=0, last_us=42)
        events = []
        for offset in (1000, 20000):
            events.append(dict(event="p3b_enqueue", sid="s", entry_ns=offset))
            for i, ready in enumerate([True, False, True, False, True]):
                events.append(dict(event="p3b_gate", sid="s", ready=ready, observed_ns=offset+(i+1)*1000))
            events.append(dict(event="p3b_admit", sid="s", admit_ns=offset+7000))
        result = audit.lifecycle(request, events, 0)
        self.assertEqual(result["admissions"], 2)
        self.assertEqual(result["gate_blocked_us"], 4)
        self.assertEqual(result["first_check_us"], 2)
        self.assertEqual(result["first_cycle_blocked_us"], 2)
        self.assertEqual(result["first_cycle_ready_gaps_us"], 2)
        self.assertEqual(result["gate_before_first_admit_us"], 6)
        self.assertEqual(result["queue_other_us"], 10)
        self.assertEqual(result["after_ready_us"], 4)

    def test_corruptions_rejected(self):
        for kind, changes in [
                ("p3b_rank", dict(order=[0, 1])), ("p3b_rank", dict(capacity=11)),
                ("p3b_gate", dict(sid="foreign")), ("p3b_admit", dict(admit_ns=1000)),
                ("p3b_issue", dict(demand_rids=["r0"])), ("p3b_issue", dict(epoch=2)),
                ("p3b_read", dict(op_id=88)), ("p3b_read", dict(offset_pages=3)),
                ("file_read", dict(at_ns=8200)),
                ("p3b_admission_order", dict(after=["r0", "r0"]))]:
            with self.subTest(kind=kind, changes=changes):
                args = fixture()
                next(e for e in args[1] if e["event"] == kind).update(changes)
                with self.assertRaises(ValueError):
                    audit.audit(*args)

    def test_issue_order(self):
        args = fixture()
        events = args[1]
        i = next(i for i, e in enumerate(events) if e["event"] == "p3b_issue")
        events[i], events[i+1] = events[i+1], events[i]
        with self.assertRaisesRegex(ValueError, "Issue order"):
            audit.audit(*args)

    def test_physical_order(self):
        args = fixture()
        for event in args[1]:
            if event.get("op_id") == 21 and event["event"] in ("file_read", "p3b_read"):
                for field in ("at_ns", "start_ns", "end_ns"):
                    if field in event:
                        event[field] += 1500
        with self.assertRaisesRegex(ValueError, "Physical reads"):
            audit.audit(*args)

    def test_attempts_and_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            client, engine, wave, sessions, _ = fixture()
            for i, status in enumerate(["failed", "finished", "finished"]):
                path = root / "trial" / f"attempt-{i}"
                path.mkdir(parents=True)
                (path / "status.json").write_text(json.dumps(dict(status=status)))
                for file, rows in [("engine-io", engine if i == 2 else []), ("client", client)]:
                    (path / f"{file}.jsonl").write_text("".join(json.dumps(e)+"\n" for e in rows))

            def inspect(path, series, paired):
                self.assertEqual(series, "active")
                paired["key"]["MDD-Base"] = dict(initial="ready", host_pool_tokens=12*64), {}
                return wave, sessions, []

            with patch("p3b_scale.demand.stages.audit"), patch.object(audit.effective, "inspect", inspect), patch.object(
                    sys, "argv", ["report", "--runs", folder, "--output", folder]):
                audit.main()
            with (root / "demand_attempts.csv").open() as stream:
                self.assertEqual([r["status"] for r in csv.DictReader(stream)], ["failed", "rejected", "finished"])
            with (root / "demand_summary.csv").open() as stream:
                self.assertEqual([r["matched_requests"] for r in csv.DictReader(stream)], ["2"])


if __name__ == "__main__":
    unittest.main()
