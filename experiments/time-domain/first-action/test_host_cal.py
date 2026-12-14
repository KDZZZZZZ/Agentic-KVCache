"""Run with python -B -m unittest discover -s experiments/time-domain/first-action -p test_host_cal.py."""

import unittest
from functools import partial

import host_cal as host
from unified.audit.host import audit
from unified.core.events import Recorder


class HostCalTest(unittest.TestCase):
    def test_compare_full_event_audit(self):
        choose = partial(host.select_main.e.methods.decide, "MDD-Exact")
        group = host._group(48, 16)
        log = Recorder()
        host._run(choose, group, log)
        reference = audit(log.rows, group, "Ours", host.protocol("Ours", "lru"))
        row = host.replay(choose, 48, 16)
        self.assertEqual(row["J_us"], reference["ready_us"])
        self.assertEqual(row["recoveries"], 48 * 6)
        for field in ("admission_us", "read_pages", "written_pages", "prefetch_reads"):
            self.assertEqual(row[field], reference[field])
        reads = [e for e in log.rows if e["kind"] == "issue"]
        distinct = {
            (r["key"], r["turn"], p)
            for r in reads
            for p in range(r["start"], r["start"] + r["count"])
        }
        self.assertEqual(row["issues"], len(reads))
        self.assertGreater(len(reads), 0)
        self.assertEqual(row["reread_pages"], row["read_pages"] - len(distinct))
        self.assertEqual(row["replans"], sum(e["kind"] == "decision" for e in log.rows))

    def test_single_session_and_future_gap(self):
        group = host._group(1, 0)
        traces = []

        def choose(jobs, m, delta):
            self.assertEqual(delta, group["page_us"])
            self.assertEqual(m, 320)
            self.assertEqual(len(jobs), 1)
            self.assertEqual(jobs[0][3], group["hold_us"])
            traces.append(jobs[0])
            return host.select_main.e.methods.decide("Ours", jobs, m, delta)

        row = host.replay(choose, 1)
        self.assertEqual((row["J_us"], row["issues"], row["recoveries"]), (0, 0, 6))
        before = traces.copy()
        traces.clear()
        group["sessions"][0]["gaps"][-1] += group["page_us"]
        host._run(choose, group, host._Stats())
        self.assertEqual(before[:-1], traces[:-1])
        self.assertEqual(len(before), 6)
        self.assertNotEqual(before[-1], traces[-1])

    def test_history_uses_only_observed_gaps(self):
        group = host._group(1, 0)
        session = group["sessions"][0]
        gaps = session["gaps"]
        gaps[:] = [100000 + 7291 * i for i in range(6)]
        traces = []

        def choose(jobs, m, delta):
            traces.append(jobs[0][2])
            return host.select_main.e.methods.decide("Ours", jobs, m, delta)

        host._run(choose, group, host._Stats(), history=True)
        expected = [session["targets"][0] * group["page_us"], *gaps[:-1]]
        self.assertEqual(traces, expected)
        # The last gap is never observed before the last decision.
        gaps[-1] *= 10
        traces.clear()
        host._run(choose, group, host._Stats(), history=True)
        self.assertEqual(traces, expected)

    def test_invalid_slice(self):
        for n, start in [(0, 0), (1, -1), (128, 1024)]:
            with self.assertRaises(ValueError):
                host._group(n, start)


if __name__ == "__main__":
    unittest.main()
