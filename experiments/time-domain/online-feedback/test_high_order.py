"""Compare the accelerated order itself to the exact-prefix Python heuristic.

Run with python -B experiments/time-domain/online-feedback/test_high_order.py -v.
The high-concurrency snapshots use the same sixth-turn construction as
lab/select_main.py. A separate 128-session replay uses the registered baseline.
"""

from itertools import zip_longest
import os
from random import Random
from shutil import which
import unittest

from high_order import order
import prefix_solver
from check_policy import boundary_case, random_case
from validate_batch import e, planners, q
from high_replay import measure, observed_simulator
from high_report import TIMING, read


class InputTests(unittest.TestCase):
    def test_full_replay_against_registered_ours(self):
        q.selection.verify_lock()
        cal, d = q.selection.calibration("copilot")
        cap = round(e.cpu.calibrated_capacity(cal, 128) * 0.5)
        ref = read(128, 0.5, "Ours")
        row = measure(
            "Ours",
            planners(["Ours"])["Ours"],
            observed_simulator(),
            cal[:128],
            cap,
            d,
            False,
        )
        for key, value in row.items():
            if key not in TIMING:
                self.assertEqual(str(value), ref[key], key)

    def test_outside_integer_kernel_domain(self):
        for jobs, m, d in (
            ([(2, 1, 0, 1)], 1, 1),
            ([(1, 1, 0, 1)] * 2, 1, 1),
            ([(2, 1, 0.25, 1)], 2, 1),
            ([(1, 0, 0, 1)], 1, 0),
            ([(1, 0, 0, 1)] * 4097, 1, 1),
            ([(10**8, 0, 0, 1)] * 100, 10**8, 10**6),
        ):
            with self.assertRaises(ValueError):
                order(jobs, m, d)


@unittest.skipUnless(
    which("clang-cl" if os.name == "nt" else "c++"), "optional C++ accelerator"
)
class HighOrderTests(unittest.TestCase):
    def compare(self, jobs, capacity, delta):
        expected = prefix_solver.exact_order(jobs, capacity, delta)
        actual = order(jobs, capacity, delta)
        self.assertIsInstance(actual, tuple)
        if actual != expected:
            index, old, new = next(
                (i, old, new)
                for i, (old, new) in enumerate(zip_longest(expected, actual))
                if old != new
            )
            # The subtest identifies the generator seed/trial or Copilot size.
            # Include the entire small input, but avoid a 1,024-row failure log.
            detail = f", jobs={jobs!r}" if len(jobs) < 16 else ""
            self.fail(
                f"first difference at rank {index}: Python={old}, native={new}, "
                f"capacity={capacity}, delta={delta}{detail}"
            )
        return expected

    def test_prefix_breakpoints(self):
        seed = 620143
        rng = Random(seed)
        crossings = 0
        for trial in range(1000):
            with self.subTest(seed=seed, trial=trial):
                draw = boundary_case if trial % 2 else random_case
                jobs, capacity, delta = draw(rng)
                expected = self.compare(jobs, capacity, delta)
                plan = prefix_solver.page.fixed(jobs, capacity, expected, delta)
                crossings += plan.L > plan.U
        self.assertGreater(crossings, 0)

    def test_ties_and_wide_time(self):
        # The first witness distinguishes exact-prefix scoring from the
        # archived optimistic event ordering even before any EDD fallback.
        jobs = [(2, 1, 38, 20), (2, 0, 24, 4), (1, 0, 8, 14), (1, 1, 39, 7)]
        for scale in (1, 10**5):
            scaled = [(n, r, w * scale, u * scale) for n, r, w, u in jobs]
            self.assertEqual(self.compare(scaled, 3, 8 * scale), (2, 1, 3, 0))
        self.compare(
            [(9000, 0, 10**11, 10**10), (8000, 7000, 0, 10**12), (6000, 0, 0, 0)],
            9000,
            10**6,
        )
        self.compare((), 1, 1)
        for hot in (0, 1):
            with self.subTest(hot=hot):
                self.compare([(1, hot, 0, 0)] * 8, 8, 1)

    def test_copilot_sixth_turn(self):
        q.selection.verify_lock()
        cal, delta = q.selection.calibration("copilot")
        for n in (16, 32, 128, 256, 512, 1024):
            with self.subTest(n=n):
                capacity = round(e.cpu.calibrated_capacity(cal, n) * 0.5)
                turns = [seq[5] for seq in cal[:n]]
                self.assertEqual(len(turns), n)
                hot = e.simulator.warm([t.pages for t in turns], capacity)
                jobs = tuple(
                    (t.pages, r, t.gap, t.estimate)
                    for t, r in zip(turns, hot, strict=True)
                )
                self.compare(jobs, capacity, delta)


if __name__ == "__main__":
    unittest.main()
