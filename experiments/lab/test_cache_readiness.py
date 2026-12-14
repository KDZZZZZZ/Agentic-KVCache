"""Check the P1 deadline census against small hand-verifiable traces."""

import unittest

import cache_readiness as audit

sim = audit.e.simulator


def measure(policy, sessions, capacity=4):
    traces = [[sim.Turn(n, gap, 1, use) for n, gap, use in seq] for seq in sessions]
    result = sim.simulate(traces, capacity, 1, policy, batch=16, mode="soft", profile="paired", actions=True)
    return audit.count_events(traces, capacity, result)


class ReadinessTests(unittest.TestCase):
    # Three requests, initially holding (0, 3, 1) of the required (2, 4, 1) pages.
    sessions = [[(2, 4, 1)], [(4, 7, 2)], [(1, 1, 1)]]

    def test_demand_only_and_hot_loss(self):
        row = measure("A", [[(1, 1, 1)], [(2, 4, 1)]], 2)
        self.assertEqual((row["lost_full"], row["never_full"]), (1, 1))
        self.assertEqual((row["due_lost"], row["due_unfilled"]), (1, 1))
        self.assertEqual((row["hot_evicted"], row["timely_reads"]), (1, 0))
        self.assertEqual((row["due_lost_initial"], row["due_lost_prefetched"]), (1, 0))

    def test_finish_at_deadline_is_ready(self):
        row = measure("RR-Evict", self.sessions)
        self.assertEqual((row["timely_reads"], row["on_time"]), (4, 3))
        self.assertEqual((row["evicted_turns"], row["due_missing"]), (1, 0))

    def test_crossing_batch_is_not_ready(self):
        row = measure("TripleKV-Oracle", self.sessions)
        self.assertEqual((row["crossing"], row["due_missing"]), (3, 3))
        self.assertEqual((row["due_lost"], row["due_unfilled"]), (2, 1))
        self.assertEqual((row["timely_reads"], row["timely_evicted"]), (2, 0))

    def test_resident_then_displaced(self):
        row = measure("MDD-Base", self.sessions)
        self.assertEqual((row["timely_reads"], row["timely_evicted"]), (5, 4))
        self.assertEqual((row["due_lost"], row["due_unfilled"]), (4, 0))
        self.assertEqual((row["due_lost_initial"], row["due_lost_prefetched"]), (1, 3))
        self.assertEqual((row["lost_full"], row["never_full"]), (2, 0))

    def test_reload_before_due_repairs_loss(self):
        row = measure("MDD-Base", [[(3, 10, 5)], [(2, 5, 1)], [(1, 11, 2)]])
        self.assertEqual((row["timely_evicted"], row["rereads"]), (2, 2))
        self.assertEqual((row["on_time"], row["due_missing"]), (3, 0))
        self.assertEqual((row["due_lost_initial"], row["due_lost_prefetched"]), (0, 0))

    def test_new_round_resets_the_peak(self):
        row = measure("A", [[(3, 2, 2), (1, 1, 1)], [(1, 1, 1), (4, 1, 2)]])
        self.assertEqual(row["needed"], 9)
        self.assertEqual(row["due_unfilled"], row["needed"] - row["hot_start"])
        self.assertEqual(row["on_time"] + row["lost_full"] + row["never_full"], 4)


if __name__ == "__main__":
    unittest.main()
