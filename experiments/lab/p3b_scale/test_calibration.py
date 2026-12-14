"""No device required. Validate the locked short-generation estimator."""
import unittest

from p3b_scale import calibration as cal


def request(rid):
    return dict(event="request", turn=1, rid=rid, sid=rid, input_tokens=264,
                actual_lcp_pages=4, first_us=1, last_us=999_999)


def start(rid, state="held", size=256):
    return dict(event="p3b_l2_at_first_token", rid=rid, at_ns=1000, resume_ns=1000,
                segments=[[1, 0, size, state, 0, False]])


def follow(rid, state="eligible"):
    return dict(event="p3b_l2_follow", rid=rid, at_ns=8000, lower_ns=4000, upper_ns=8000,
                changed=[[1, 0, 256, state]] if state else [],
                right_censored=[] if state else [[0, 256]])


class ShortCalibration(unittest.TestCase):
    def test_native_release_not_generation_duration(self):
        samples = cal.hold_samples([request("a"), request("b"), request("c")],
                                   [start("a"), follow("a"), start("b", "absent"), start("c", "eligible")])
        self.assertEqual([(s["lower_us"], s["upper_us"]) for s in samples], [(3, 7), (0, 0), (0, 0)])
        self.assertEqual(cal.summarize_hold(samples)["median_upper_us"], 0)

    def test_unmeasured_is_not_free(self):
        events = [start("a"), follow("a"), start("b"), follow("b", None),
                  start("c", "absent", 64), start("d"), follow("d", "changed_node")]
        samples = cal.hold_samples([request(c) for c in "abcde"], events)
        self.assertEqual([s["state"] for s in samples],
                         ["interval_observed", "right_censored", "incomplete_matched_path",
                          "changed_topology", "unobserved"])
        self.assertEqual(samples[1]["lower_us"], 7)
        self.assertIsNone(cal.summarize_hold(samples)["median_upper_us"])
        self.assertIsNone(cal.summarize_hold(samples[:2])["median_upper_us"])
        with self.assertRaises(ValueError):
            cal.hold_samples([request("a")], [])

    def test_only_full_deliveries_after_barrier(self):
        def batch(duration, requested=16, completed=16, when=5000):
            return dict(event="p3b_page_batch", rid="x", pages=requested, completed=completed,
                        start_ns=when, end_ns=when + duration * 1000)

        rows, cost = cal.transfer_samples(
            [batch(32), batch(64), batch(88, 8, 8), batch(4000, completed=0),
             batch(1600, when=0), dict(event="file_read")], 5, 16)
        self.assertEqual(len(rows), 4)
        self.assertEqual(cost, 3)
        self.assertEqual(sum(r["included"] for r in rows), 2)
        with self.assertRaises(ValueError):
            cal.transfer_samples([batch(1, completed=4)], 5, 16)
        with self.assertRaises(ValueError):
            cal.transfer_samples([batch(-1)], 5, 16)


if __name__ == "__main__":
    unittest.main()
