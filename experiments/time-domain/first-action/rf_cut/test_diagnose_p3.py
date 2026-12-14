from collections import Counter
from types import SimpleNamespace
import unittest

from diagnose_p3 import account_blocking, split_ready, timeline


class ReadTiming(unittest.TestCase):
    def test_clips_reads_to_time_after_due(self):
        read = dict(get_start_us=10, get_end_us=20, wall_us=25)
        self.assertEqual(split_ready(5, 30, [read]), (5, 10, 10, 0))
        self.assertEqual(split_ready(15, 30, [read]), (0, 5, 10, 0))
        self.assertEqual(split_ready(23, 30, [read]), (0, 0, 7, 0))
        self.assertEqual(split_ready(29, 30, [read]), (0, 0, 0, 1))
        self.assertEqual(split_ready(27, 30, []), (0, 0, 0, 3))
        with self.assertRaises(ValueError):
            split_ready(5, 30, [read, read])
        with self.assertRaises(ValueError):
            split_ready(10, 22, [read])

    def test_lane_occupancy_uses_actual_unread_pages_and_live_waiters(self):
        def job(key, hot, due):
            return SimpleNamespace(key=key, turn=1, pages=16, host=hot, ready=hot == 16, due=due)

        snapshot = SimpleNamespace(version=2, pending=[
            job("self", 12, 14), job("cold", 0, 8), job("same", 12, 11),
            job("hot", 16, 4), job("future", 3, 16)])
        issued = dict(at=15, version=2, count=4, key="self", due=14)
        publication = dict(get_start_us=17, wall_us=25)
        rows: dict[tuple[str, int], dict] = {("cold", 1): {}, ("same", 1): {}}
        counts: Counter[str] = Counter()
        account_blocking(rows, snapshot, issued, publication, counts)
        self.assertEqual(counts["shorter_us"], 8)
        self.assertEqual(counts["later_shorter_us"], 8)
        self.assertEqual(counts["equal_or_larger_us"], 8)
        with self.assertRaises(ValueError):
            account_blocking(rows, snapshot, issued, publication, counts)

    def test_queue_is_half_open_and_excludes_cache_hits(self):
        sec = 1_000_000
        rows = {
            ("s0", 0): dict(finished=sec),
            ("s0", 1): dict(due=10*sec, before=10*sec, first=21*sec, finished=22*sec),
            ("s1", 1): dict(due=10*sec, before=0, first=11*sec, finished=12*sec),
        }
        times = list(timeline(rows, [], []))
        self.assertEqual([r["waiting_get"] for r in times], [0, 1, 0, 0])
        self.assertEqual(times[1]["waiting_first"], 2)


if __name__ == "__main__":
    unittest.main()
