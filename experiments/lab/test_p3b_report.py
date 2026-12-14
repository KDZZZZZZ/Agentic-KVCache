"""Offline planner and matched-wave checks. No inference server required."""
from pathlib import Path
import unittest
from unittest.mock import patch

from p3b_scale import backend, report, view


def trial(name, total, output="same", **kwargs):
    row = dict(policy=name, design_key="new", dispatch="overlap-v1", initial="ready", pack="test",
               concurrency=1, run_id=name, warm_sha256="w", token_lengths_sha256="t", prior_lcp_sha256="l",
               gpu_pool_tokens=64, host_pool_tokens=128, storage_files=2, sum_return_first_us=total,
               sum_return_end_us=total+10, sum_jct_us=total+20, wave_us=total+20, timed_gets=1,
               p1_status="verified", p1_checked=1, first_prefetch_us=5, pins_before_prefetch=0,
               due_by_first_prefetch=0, completed_pins=1, completed_prefetches=1, completed_demotes=0,
               control_errors=0, noncompleted_actions=0, unavailable_residency_responses=0,
               restores_measured=1, sum_submit_lag_us=3, observed_multi=0, snapshots=1, multi_missing=0,
               solver_calls=1, first_jobs=1, first_missing=1, first_decision_us=4, second_snapshot_us=None,
               second_missing=None)
    row.update(kwargs)
    return row, {"sid": output}


def as_csv(rows):
    return [{k: str(v) if v is not None else "" for k, v in r.items()} for r in rows]


class ReportTests(unittest.TestCase):
    def test_planner_replay_and_divergence(self):
        jobs = [(6, 4, 5, 8), (4, 2, 5, 3), (2, 0, 0, 1)]
        plugins = report.plugins()
        self.assertIn("Relocate-1", plugins)
        self.assertIn("Rank-Path", plugins)
        for name, path in plugins.items():
            with self.subTest(name=name):
                row = dict(policy=name, planner_sha256=report.lab.sources(name, path))
                result = backend.choose(name, jobs, 6, 3, path)
                plan = dict(jobs=jobs, order=list(result.order), keep=list(result.keep), delay=list(result.delay))
                self.assertEqual(report.check_plans(row, [plan], 6, 3), ("verified", 1))
                plan["delay"][0] += 1
                with self.assertRaisesRegex(ValueError, "diverged"):
                    report.check_plans(row, [plan], 6, 3)

    def test_unverified_source_and_no_plans(self):
        path = report.plugins()["Relocate-1"]
        hashes = report.lab.sources(path.stem, path)
        row = dict(policy=path.stem, planner_sha256=hashes)
        self.assertEqual(report.check_plans(row, [], 6, 3), ("no-plans", 0))
        with patch.object(report.lab, "sources", side_effect=FileNotFoundError):
            self.assertEqual(report.check_plans(row, [{}], 6, 3), ("unverified", 0))
        hashes["experiments/lab/engine.py"] = "changed"
        self.assertEqual(report.check_plans(row, [{}], 6, 3), ("unverified", 0))
        hashes["elsewhere/Relocate-1.py"] = hashes.pop(report.lab.relative(path))
        with patch.object(report.lab, "plugin", side_effect=AssertionError("loaded an untrusted path")):
            self.assertEqual(report.check_plans(row, [{}], 6, 3), ("unverified", 0))

    def test_only_pair_within_design(self):
        subject = trial("Rank-Path", 75, "other", first_prefetch_us=None, control_errors=1)
        ours = trial("Ours", 100)
        mdd = trial("MDD-Base", 50)
        old = trial("MDD-Base", 200, design_key="old", dispatch="serial")
        with self.assertRaisesRegex(ValueError, "Design mismatch"):
            report.compare(subject, old)
        group = {"Rank-Path": subject, "Ours": ours}
        self.assertEqual(len(report.comparisons(group)[1]), 1)
        group["MDD-Base"] = mdd
        base, candidates = report.comparisons(group)
        self.assertEqual([p["control"] for p in candidates], ["Ours", "MDD-Base"])
        self.assertEqual([p["sum_return_first_us_gain_pct"] for p in candidates], [25, -50])
        self.assertEqual(candidates[0]["control_errors"], 1)
        self.assertEqual(candidates[0]["ref_control_errors"], 0)
        self.assertEqual(candidates[0]["outputs_differ"], 1)
        self.assertIsNone(candidates[0]["first_prefetch_us"])
        rows = as_csv([s for s, _ in (*group.values(), old)])
        html = view.render(rows, as_csv(base), [], as_csv(candidates))
        self.assertLess(html.index("overlap-v1"), html.index("旧版串行"))
        self.assertIn("Rank-Path", html)
        self.assertIn("输出不同 1/1", html)
        self.assertIn("+25.00%", html)
        self.assertIn("-50.00%", html)


class RepeatAudit(unittest.TestCase):
    def test_preparation_timeout_is_visible(self):
        event = dict(event="warm_timeout", timeout_s=90, last={"files": 671}, expected_files=679)
        with patch.object(report, "rows", return_value=[event]):
            reason = report.attempt_error(Path("status.json"), dict(status="failed", error=""))
        self.assertIn("671/679", reason)
        self.assertIn("no measured wave", reason)

    def test_repeated_controls_kept_apart(self):
        main = as_csv([trial(name, 100)[0] for name in (*view.POLICIES, "Rank-Path")])
        repeat = as_csv([trial(name, 80)[0] for name in view.POLICIES])
        html = view.render(main, [], [], repeat=(repeat, [], []))
        self.assertIn("反序复测", html)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            view.render(main, [], [], repeat=(repeat[:-1], [], []))


if __name__ == "__main__":
    unittest.main()
