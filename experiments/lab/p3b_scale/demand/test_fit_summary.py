import unittest

from p3b_scale.demand.fit_summary import split_opening


class OpeningPartitionTest(unittest.TestCase):
    def setUp(self):
        # All three read after warmup, but only the first needed storage at the barrier.
        self.events = {
            i: dict(prefix_pages=3, warm_missing_pages=int(i == 0), due_us=1_000_000,
                    gate_before_first_admit_us=(i + 2) * 1_000_000,
                    first_admit_us=(i + 3) * 1_000_000, completed_pages=i + 1, cached_tokens=64 * (i + 1))
            for i in range(3)}
        self.row = dict(cohort=2, gate_s=3, admit_s=5, full_gate_s=6, full_admit_s=9)

    def test_rereads_do_not_change_membership(self):
        split_opening(self.events, [0, 1, 3], self.row)
        for i, name in enumerate(("cold", "host", "gpu")):
            self.assertEqual(self.row[name + "_count"], 1)
            self.assertEqual(self.row[name + "_gate_s"], i + 1)
            self.assertEqual(self.row[name + "_pages"], i + 1)
            self.assertEqual(self.row[name + "_incomplete"], int(i < 2))

    def test_missing_coverage_and_mismatched_timing_are_rejected(self):
        for gpu in ([0, 1], [3, 1, 3], [0, 0, 0]):
            with self.assertRaises(ValueError):
                split_opening(self.events, gpu, self.row.copy())
        with self.assertRaisesRegex(ValueError, "reconcile"):
            split_opening(self.events, [0, 1, 3], dict(self.row, full_admit_s=6))
