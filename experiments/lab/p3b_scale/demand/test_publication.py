import unittest

from p3b_scale.demand.publication import eligible


class PublicationTest(unittest.TestCase):
    def test_only_complete_publications_count(self):
        e = dict(warm_missing_pages="1", prefix_pages="2", cached_tokens="128", due_us="10",
                 gate_before_first_admit_us="18")
        r = dict(op_id="9", issued_pages="1", completed_pages="1", end_us="8")
        pub = {9: dict(tokens=64, at_ns=114000)}
        self.assertEqual(eligible(e, [r], pub, 100), 4)
        self.assertEqual(eligible(dict(e, due_us=15), [r], pub, 100), 0)
        self.assertIsNone(eligible(e, [r], {}, 100))
        self.assertIsNone(eligible(e, [], pub, 100))
        self.assertIsNone(eligible(e, [r, r], pub, 100))
        self.assertIsNone(eligible(dict(e, cached_tokens=64), [r], pub, 100))
        self.assertIsNone(eligible(e, [dict(r, completed_pages=0)], pub, 100))
        self.assertIsNone(eligible(e, [dict(r, end_us="16")], pub, 100))
