"""Small fixtures for the offline P3b client audit."""

import unittest

from ttft_audit import digest, distribution, paired, recover


def client():
    replies = [
        dict(
            rid=f"chain-s0-{t}",
            ids=[t] * 8,
            due=10 * t,
            sent=10 * t + 1,
            first=10 * t + 2,
            finished=10 * t + 3,
        )
        for t in reversed(range(7))
    ]
    return dict(
        barrier=dict(anchor=0),
        replies=replies,
        output_sha256=digest({r["rid"]: r["ids"] for r in replies}),
    )


class ClientAuditTest(unittest.TestCase):
    def test_recovery_identity_and_exclusion(self):
        data = client()
        waits, gaps = recover(data, 1, data["output_sha256"], 12)
        self.assertEqual(waits, {(0, t): 2 for t in range(1, 7)})
        self.assertEqual(set(gaps.values()), {7})
        with self.assertRaisesRegex(ValueError, "TTFT"):
            recover(data, 1, data["output_sha256"], 14)

    def test_invalid_client(self):
        for bad in (dict(rid="chain-s0-0"), dict(first=59), dict(ids=[0] * 8)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                data = client()
                data["replies"][0].update(bad)
                recover(data, 1, data["output_sha256"], 12)

    def test_nearest_rank(self):
        dist = distribution(range(100, 0, -1))
        self.assertEqual([dist[f"p{q}_us"] for q in (50, 95, 99)], [50, 95, 99])
        self.assertEqual(dist["mean_us"], 50.5)

    def test_pair_by_key_and_session(self):
        front = {(s, t): 100 * s + t for s in range(2) for t in range(1, 7)}
        ref = dict(reversed(list(front.items())))
        ref[0, 1] += 2
        ref[0, 6] -= 2
        ref[1, 2] += 4
        rows = {r["turn"]: r for r in paired(front, ref)}
        self.assertEqual((rows[1]["wins"], rows[6]["losses"]), (1, 1))
        self.assertEqual(rows["all"]["ties"], 9)
        self.assertEqual(rows["session"]["ties"], 1)
        self.assertEqual(rows["session"]["saved_us"], 4)
        self.assertEqual(sum(rows[t]["saved_us"] for t in range(1, 7)), 4)
        ref.pop((0, 1))
        with self.assertRaisesRegex(ValueError, "unmatched"):
            list(paired(front, ref))


if __name__ == "__main__":
    unittest.main()
