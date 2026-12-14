"""Use synthetic cases to test what can and cannot enter the P1 replay."""
import unittest

from p3b_scale.demand import parity


def fixture():
    design = dict(n=2, config=dict(capacity={"scaled": 6}, service_us_by_bucket=[99, None, None]))
    group = [dict(sid=sid, turns=[dict(ids=[1] * (n * 64 + 8)), dict(gap_us=due)])
             for sid, n, due in [("gpu", 2, 40), ("part", 5, 70)]]
    events = [dict(event="tool_wait", sid=sid, start_us=1000, due_us=1000 + due)
              for sid, due in [("gpu", 40), ("part", 70)]]
    events.extend([
        dict(event="owner_parity", free=3), dict(event="discovery", pool={"host_tokens": 7 * 64}),
        dict(event="warm_state", coverage={
            "gpu": dict(gpu=[[0, 128]], host=[[0, 64], [64, 128]]),
            "part": dict(gpu=[[0, 64]], host=[[0, 128]])}),
        dict(event="plan", at_us=1050, jobs=[[4, 1, 20, 99]]),
        dict(event="request", sid="part", first_us=98000, last_us=99000)])
    return design, group, events


class ParityTest(unittest.TestCase):
    def test_only_compare_the_matched_sessions(self):
        rows: list[dict] = [dict(session=1, due_us=30, warm_missing_pages=0, physical_ops=1, completed_pages=3,
                     first_admit_us=41, first_us=45, gate_before_first_admit_us=40.5, return_first_us=15,
                     return_end_us=20, gate_blocked_us=6.5, first_enqueue_us=31.5, first_check_us=34,
                     first_cycle_blocked_us=6, first_cycle_ready_gaps_us=.5),
                dict(session=0, physical_ops=2, completed_pages=7, gate_blocked_us=99)]
        stats = parity.compare_sessions(rows, [(4, 4, 30, 1)], [1], 2)
        self.assertEqual(stats["gpu_due_gate_us"], 10.5)
        self.assertEqual(stats["gpu_gate_blocked_us"], 6.5)
        self.assertEqual(stats["gpu_due_enqueue_us"], 1.5)
        self.assertEqual(stats["gpu_enqueue_check_us"], 2.5)
        self.assertEqual(stats["gpu_first_cycle_blocked_us"], 6)
        self.assertEqual(stats["gpu_first_cycle_ready_gaps_us"], .5)
        self.assertEqual(stats["gpu_cohort_read_pages"], 3)
        self.assertEqual(stats["gpu_reads_outside_cpu"], 2)
        self.assertEqual(stats["gpu_new_misses"], 1)
        self.assertEqual(stats["gpu_hot_read_pages"], 3)
        with self.assertRaises(ValueError):
            parity.compare_sessions(rows, [(4, 4, 31, 1)], [1], 2)
        rows[0]["first_check_us"] = 35
        with self.assertRaisesRegex(ValueError, "decomposition"):
            parity.compare_sessions(rows, [(4, 4, 30, 1)], [1], 2)

    def test_original_deadlines_and_inclusive_storage(self):
        args = fixture()
        jobs, sessions, opening = parity.opening(*args)
        self.assertEqual(jobs, [(4, 1, 70, 99)])
        self.assertEqual(sessions, [1])
        self.assertEqual(opening["host_configured"], 6)
        self.assertEqual(opening["host_pool"], 7)
        self.assertEqual(opening["free_measured"], 3)
        self.assertEqual(opening["free_implied"], 6)
        self.assertEqual(opening["gpu_host_overlap"], 3)
        self.assertEqual(opening["visible_capacity"], 4)
        args[-1][-1]["first_us"] = 1052
        args[-1][-2]["jobs"][0][2] = 0
        self.assertEqual(parity.opening(*args), (jobs, sessions, opening))

    def test_reject_drift(self):
        args = fixture()
        args[-1][0]["due_us"] += 1
        with self.assertRaisesRegex(ValueError, "gap drift"):
            parity.opening(*args)
        with self.assertRaisesRegex(ValueError, "Unaligned"):
            parity.pages([[0, 63]])

    def test_controls_and_timing(self):
        for name in ("A", "Ours", "MDD-Base", "CacheWise", "TripleKV-Oracle"):
            with self.subTest(name=name):
                starts, stats = parity.replay([(4, 1, 70, 99)], [3], name, 4, 10, 16)
                self.assertEqual(stats["respect_order"], name == "Ours")
                self.assertEqual(stats["refresh_on_return"], name == "Ours")
                self.assertEqual(stats["cpu_read_pages"], 3)
                self.assertEqual(starts[0]["session"], 3)
                self.assertEqual(stats["cpu_J_us"], 30 if name == "A" else 0)
                self.assertEqual(stats["cpu_cold_ready_by_due"], int(name != "A"))
                self.assertEqual(stats["cpu_cold_ready_sessions"], "[]" if name == "A" else "[3]")

    def test_initial_hits_are_excluded_and_late_transfers_are_not_ready(self):
        _, stats = parity.replay([(4, 1, 12, 99), (1, 1, 5, 99)], [2, 7], "Ours", 5, 10, 16)
        self.assertEqual(stats["cpu_cold_started_before_due"], 1)
        self.assertEqual(stats["cpu_cold_ready_by_due"], 0)

    def test_order_versus_clock_and_promoted_demand(self):
        _, _, events = fixture()
        events.extend([
            dict(event="action_submit", kind="prefetch", session=1, sid="part", message_id="a", at_us=1020),
            dict(event="action_end", kind="prefetch", message_id="a", at_us=1220)])
        cpu = [dict(session=i, pages=2, start_us=j * 20, prefetch=j == 0)
               for j, i in enumerate([1, 0, 1])]
        hardware = [dict(session=i, read_pages=2 if j != 1 else 1, issue_us=99 + j * 100,
                         start_us=100 + j * 100, end_us=110 + j * 100, speculative="False")
                    for j, i in enumerate([1, 0, 0])]
        result, reads = parity.compare(cpu, hardware, events, 10, 1)
        self.assertEqual(result["first_time_diff"], 1)
        self.assertEqual(result["first_read_diff"], 2)
        self.assertEqual(result["first_target_diff"], 3)
        self.assertEqual(result["prefetch1_submit_gap_us"], 20)
        self.assertEqual(result["read1_start_gap_us"], 100)
        self.assertEqual(result["read2_start_gap_us"], 180)
        self.assertFalse(reads[0]["gpu_prefetch"])
        self.assertEqual(len(reads), 3)

    def test_unpaired_read_has_no_time_gap(self):
        _, _, events = fixture()
        cpu = [dict(session=1, pages=2, start_us=0, prefetch=True)]
        result, rows = parity.compare(cpu, [], events, 10, 8)
        self.assertEqual(result["first_target_diff"], 1)
        self.assertIsNone(rows[0]["start_gap_us"])
