import csv
import unittest

from selection_report.p3 import OUT, count_reads, page_ids


class ReadAccounting(unittest.TestCase):
    def test_private_prefix_and_branching(self):
        inputs = [[1, 2], [1, 2], [1, 3], [1, 3]]
        graph, count = page_ids([dict(key=k, targets=[2, 1, 2], inputs=inputs)
                                 for k in ("a", "b")], 1)
        self.assertEqual(count, 6)
        self.assertEqual(graph["a", 1][0], graph["a", 3][0])
        self.assertNotEqual(graph["a", 1][1], graph["a", 3][1])
        self.assertTrue(set(graph["a", 1]).isdisjoint(graph["b", 1]))

    def test_same_tick_publication_and_duplicate_reads(self):
        def event(kind, at, **kw):
            return dict(kind=kind, key="s", at=at, **kw)

        def get(ticket, t):
            return [event("issue", t, ticket=ticket, start=0, count=1, demand=False),
                    event("publish", t+1, ticket=ticket, start=0, count=1)]

        issued, published = get(2, 9)
        events = [event("suspend", 0, turn=1, pages=1, due=10), *get(1, 5),
                  event("evict", 7, tier="host", before=1, count=1), issued,
                  event("return", 10), published, event("ready", 10), event("admit", 11),
                  event("suspend", 12, turn=2, pages=1, due=20), *get(3, 14),
                  event("return", 20), event("ready", 20), event("admit", 21), event("complete", 22)]
        ids = {("s", 1): [0], ("s", 2): [0]}
        c = count_reads(events, ids, "a")
        self.assertEqual((c["read"], c["unique"], c["within"], c["across"]), (3, 1, 1, 1))
        self.assertEqual((c["timely"], c["on_time"], c["ready_us"]), (2, 3, 0))
        with self.assertRaises(ValueError):
            count_reads(events[:-1], ids, "a")

    def test_registered_hint_can_start_after_due(self):
        def e(kind, at, **kw):
            return dict(kind=kind, at=at, wall_us=at, key="s", **kw)
        read = dict(ticket=1, count=1, start=0)
        c = count_reads([e("suspend", 0, turn=1, due=2, pages=1), e("issue", 1, demand=False, **read),
                         e("return", 3), e("publish", 6, get_start_us=4, **read),
                         e("ready", 6), e("admit", 9), e("complete", 10)], {("s", 1): [0]}, "b")
        self.assertEqual((c["stale_prefetch"], c["early_start"], c["before_get_us"]), (1, 0, 2))

    def test_saved_tables(self):
        for stage in "ab":
            with (OUT / f"p3{stage}.csv").open(encoding="utf8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len({(r["size"], r["method"]) for r in rows}), 64)
            self.assertEqual(sum(int(r["recoveries"]) for r in rows), 116736)
            for r in rows:
                def num(k):
                    return int(r[k])
                self.assertEqual(num("read_pages"), num("within_turn_rereads") +
                                 num("distinct_pages") + num("cross_turn_rereads"))
                self.assertEqual(num("read_pages"), num("early_start_pages") + num("start_after_due_pages"))
                self.assertEqual(num("early_start_pages"), num("timely_kept_pages") +
                                 num("timely_evicted_pages") + num("inflight_pages"))
                if stage == "b":
                    self.assertAlmostEqual(float(r["all_ttft_s"]),
                                           float(r["initial_ttft_s"]) + float(r["restore_ttft_s"]))
            cut = {r["method"]: r for r in rows if r["size"] == "1024"}
            if stage == "a":
                for field in ("ready_s", "read_pages", "within_turn_rereads", "cross_turn_rereads"):
                    self.assertEqual(cut["RF-Cut"][field], cut["Rank-Frontier"][field])


if __name__ == "__main__":
    unittest.main()
