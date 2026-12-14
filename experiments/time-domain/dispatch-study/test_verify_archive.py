"""Offline checks without needing the uploaded research archive."""

import itertools
import tempfile
import unittest
from pathlib import Path

import verify_archive as archive


class HistoricalChecks(unittest.TestCase):
    def test_modified_archive_rejected_before_extraction(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "untrusted.zip"
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Unreviewed"):
                archive.verify(path)

    def test_pair_bound_general_and_ready(self):
        slack = False
        for p in itertools.product((1, 3), repeat=3):
            for w in itertools.product((-1, 2, 4, 5), repeat=3):

                def cost(order):
                    clock = 2
                    total = 0
                    for i in order:
                        clock += p[i]
                        total += max(0, clock - w[i])
                    return total

                opt = min(map(cost, itertools.permutations(range(3))))
                bound = archive.pair_bound(p, w, 2)
                self.assertLessEqual(bound, opt)
                if max(w) <= 2:
                    self.assertEqual(bound, opt)
                slack |= bound < opt
        self.assertTrue(slack)


if __name__ == "__main__":
    unittest.main()
