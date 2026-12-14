"""Checks for fixed-service and real-time P3b diagnostics."""
from itertools import permutations
import unittest

from p3b_scale.demand.pressure import GateWave, compare_gates, gate_parts, lower_bound, partition


class PressureTest(unittest.TestCase):
    def test_comparison_keeps_omitted_wait_and_uses_later_entry(self):
        def wave(name, entry):
            row = dict(n=3, policy=name, ready_s=30e-6, run_id=name)
            event = dict(due_us=0, first_enqueue_us=entry, first_check_us=8, gate_before_first_admit_us=10)
            events = {i: dict(event, warm_missing_pages=int(i < 2)) for i in range(3)}
            return GateWave(row, events, {0: 3, 1: 4}, {0}, [0, 1, 2])

        five, _, pair, _ = compare_gates(dict(Ours=wave("Ours", 1), MDD=wave("MDD", 7)))
        self.assertEqual((five["matched"], five["remaining_cold_s"], five["host_s"]), (1, 10e-6, 10e-6))
        self.assertEqual((pair["matched"], pair["remaining_cold_s"], pair["common_before_check_s"]), (2, 0, 2e-6))

    def test_gate_uses_both_waves_and_clips_early_publication(self):
        row = dict(due_us=10, first_enqueue_us=12, first_check_us=16, gate_before_first_admit_us=20)
        parts = gate_parts(row, 7, 15)
        self.assertEqual((parts["to_publish"], parts["before_entry"], parts["before_check"],
                          parts["after_check"]), (0, 2, 4, 4))
        self.assertEqual((parts["common_before_check"], parts["common_after_check"]), (1, 4))
        late = gate_parts(row, 19, 25)
        self.assertEqual((late["to_publish"], late["before_check"], late["after_check"]), (9, 0, 1))
        self.assertEqual(late["common_before_check"] + late["common_after_check"], 0)
        with self.assertRaises(ValueError):
            gate_parts(row, 21, 21)

    def test_completed_pages_can_be_reassigned_on_every_deadline(self):
        # A three-page job due at 0, one page due at 3. One page has been
        # served at 3, so the relaxed queue can instantly finish the new job.
        # Backlog is one from 0 through 8, then zero.
        self.assertEqual(lower_bound([(0, 3), (3, 1)], [2, 4, 6, 8]), (8, 3))
        self.assertEqual(lower_bound([(6, 1), (6, 2)], [1, 2, 3]), (0, 0))

    def test_tied_deadlines_and_short_jobs(self):
        self.assertEqual(lower_bound([(2, 2), (2, 1)], [1, 3, 5]), (3, 2))
        with self.assertRaises(ValueError):
            lower_bound([(2, 2)], [1])

    def test_relaxation_does_not_exceed_any_page_schedule(self):
        jobs = [(0, 2), (2, 2), (3, 1)]
        service = [1, 2, 4, 6, 9]
        floor, _ = lower_bound(jobs, service)
        for order in set(permutations([0, 0, 1, 1, 2])):
            finish = dict(zip(order, service, strict=True))
            wait = sum(max(0, finish[i] - d) for i, (d, _) in enumerate(jobs))
            self.assertLessEqual(floor, wait)

    def test_clip_to_due_and_stop_service_at_own_read_end(self):
        lane = [(1, 4, "gpu"), (5, 9, "cold"), (10, 14, "host")]
        parts = partition(lane, [(2, 9, 12), (18, 14, 16)])
        self.assertEqual(parts, dict(gpu=2, cold=4, gap=1, publish=3, host=0))
        with self.assertRaises(ValueError):
            partition([(1, 4, "gpu"), (3, 6, "host")], [(0, 6, 7)])
