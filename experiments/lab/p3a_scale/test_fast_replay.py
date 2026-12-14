"""Regression checks without real file or GPU traffic."""

import sys
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p3a_scale import fast_replay as f  # noqa: E402


class FastReplay(unittest.TestCase):
    def test_schedule_balances_positions(self):
        cases = list(f.schedule())
        self.assertEqual(len(set(cases)), 9)
        for index in range(3):
            self.assertCountEqual([name for _, _, name in cases[index::3]], f.METHODS)

    def test_accounting_clips_wait_at_return_and_resume(self):
        row: dict[str, Any] = dict(
            events=[dict(event="resume", at=11, due=1), dict(event="resume", at=8, due=5)],
            J_us=13, read_pages=2, replans=1, plan_ns=[[0, 2000]],
            delivery=[dict(pages=2, submit_ns=3000, start_ns=4000, queue_us=1, effective_us=7, get_us=4)],
            get_ns=[[4000, 6000], [7000, 9000]],
        )
        self.assertEqual(f.decompose(row), dict(
            wait_plan_us=1, wait_queue_us=1, wait_get_us=6, wait_delivery_us=3, wait_other_us=2,
        ))
        row["plan_ns"] = [[0, 4000]]
        with self.assertRaisesRegex(ValueError, "overlapping clocks"):
            f.decompose(row)
        row["plan_ns"] = [[0, 2000]]
        row["get_ns"][0][0] += 1
        with self.assertRaisesRegex(ValueError, "GET clock"):
            f.decompose(row)

    def test_fixed_clock_reproduces_complete_execution(self):
        cfg, traces, _, sim, decide, _ = f.inputs()
        outputs = []
        for name in ("Ours", "Lazy-Prefix"):
            def choose(policy, jobs, cap, delta):
                return decide[name](tuple(jobs), cap, delta)

            with patch.object(sim, "decide", choose):
                row = sim.simulate(traces, cfg["capacity"][f.N], cfg["calibration"], "Ours",
                                   batch=cfg["batch"], profile="paired", mode="soft",
                                   trace_plans=True, actions=True)
            outputs.append((row["J_us"], row["read_pages"], row["events"]))
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(outputs[0][0], 66_706_453)


if __name__ == "__main__":
    unittest.main()
