"""A partial queue or a mismatched wave must not be presented as a full comparison."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from p3b_scale.demand import matrix


class MatrixTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.keys = [str(n) for n in matrix.SIZES]
        self.tables: dict[str, list] = dict(metrics=[], metrics_pairs=[], parity=[])
        for n, key in zip(matrix.SIZES, self.keys):
            for policy in matrix.POLICIES:
                run = f"{key}_{policy}"
                folder = self.folder / run
                folder.mkdir()
                env: dict = dict.fromkeys(("versions", "engine_args", "model_sha256", "batch", "flight_limit",
                                     "registry_ack_limit", "refill", "pipelined"), "same")
                env.update(owner_progress="v1", source=dict(owner_progress=dict(inputs={"progress.py": "v1"})))
                (folder / "design.json").write_text(json.dumps(env))
                self.tables["metrics"].append(dict(policy=policy, run_id=run, design_key=key, n=n, owner_progress="True",
                    obsolete_issues=0, lane_error="", control_exceptions="0", inference_queue_count=0,
                    control_queue_count=0, initial_missing=2, retired_pages_freed=1, live_pages_freed=1,
                    freed_pages=2, sum_read_pages=3, protected_losses=0, timely_full_transfer=1,
                    timely_host_confirmed=1, owner_poll_issues=1, owner_poll_publications=1, control_errors=0))
                self.tables["parity"].append(dict(run_id=run, scope="visible", design_key=key,
                    initial_missing=2, cpu_jobs=3, gpu_gate_blocked_us=0, gpu_cohort_read_pages=3,
                    gpu_due_enqueue_us=500_000, gpu_enqueue_check_us=8_500_000 if policy == "Ours" else 9_500_000,
                    gpu_first_cycle_blocked_us=0, gpu_first_cycle_ready_gaps_us=0,
                    cpu_J_us=0, gpu_due_gate_us=9_000_000 if policy == "Ours" else 10_000_000))
                if policy != "Ours":
                    self.tables["metrics_pairs"].append(dict(run_id=key + "_Ours", ref_run_id=run, eligible="True"))

    def collect(self):
        with patch.object(matrix, "read", side_effect=lambda _, k: self.tables[k]):
            return matrix.collect(self.folder, self.folder, self.keys)

    def test_only_report_scheduling_measures(self):
        records = self.collect()
        self.assertEqual(len(records), 15)
        text = matrix.render(records)
        self.assertEqual(text.count("+10.00%"), 12)
        for metric in ("TTFT", "TTLT", "P95", "吞吐", "tokens/s"):
            self.assertNotIn(metric, text)

    def test_incomplete_or_unpaired_is_rejected(self):
        self.tables["metrics_pairs"].pop()
        with self.assertRaisesRegex(ValueError, "Unaudited"):
            self.collect()
        self.tables["metrics"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.collect()

    def test_cannot_mix_runtimes(self):
        design = self.folder / "256_Ours" / "design.json"
        data = json.loads(design.read_text())
        data["versions"] = "changed"
        design.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "environment changed"):
            self.collect()

    def test_reject_lost_waiting_time(self):
        self.tables["parity"][0]["gpu_due_enqueue_us"] = 0
        with self.assertRaisesRegex(ValueError, "Unbalanced"):
            self.collect()
