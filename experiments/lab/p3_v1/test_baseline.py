"""Regression checks against archived readings only."""

import csv
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from .baseline import HERE, Baseline


class BaselineTest(unittest.TestCase):
    def setUp(self):
        self.baseline = Baseline()

    def test_all_groups_compare_to_themselves(self):
        b = self.baseline
        self.assertEqual(len(b.rows), 30)
        for (stage, size, policy), row in b.rows.items():
            with self.subTest(stage=stage, size=size, policy=policy):
                comparisons = b.compare(stage, size, row)
                self.assertEqual([c["baseline"] for c in comparisons], b.lock["policies"])
                own = comparisons[b.lock["policies"].index(policy)]
                self.assertEqual(own["gain_pct"], 0)
                self.assertEqual(own["metric"], "ready_us" if stage == "a" else "first_us")
                self.assertEqual(own["candidate_us"], row[own["metric"]])

    def test_paired_report(self):
        b = self.baseline
        with ZipFile(b.release) as z:
            data = z.read("reports/local_lru_first_paired.csv")
        pairs = list(csv.DictReader(data.decode().splitlines()))
        self.assertEqual(len(pairs), 12)
        for line in pairs:
            size = int(line["size"])
            result = b.compare("b", size, b.rows["b", size, line["method"]])
            pair = next(c for c in result if c["baseline"] == line["baseline"])
            self.assertEqual(pair["gain_pct"], float(line["ours_gain_pct"]))
            for side, source in (("candidate", "ours"), ("baseline", "base")):
                for dst, src in (("us", "ttft_us"), ("ready_us", "ready_us"),
                                 ("admission_us", "admission_us")):
                    self.assertEqual(pair[f"{side}_{dst}"], int(line[f"{source}_{src}"]))

    def test_refuse_wrong_pair_or_timing(self):
        b = self.baseline
        row = b.rows["b", 64, "Ours"]
        for field, value in (("n", 383), ("input", ""), ("warm", ""), ("outputs", ""),
                             ("ready_us", -1), ("admission_us", 0), ("first_us", 1.5)):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                b.compare("b", 64, row | {field: value})
        with self.assertRaises(ValueError):
            b.compare("a", 128, b.rows["a", 64, "Native"])

    def test_zero_denominator(self):
        b = self.baseline
        b.rows["a", 64, "Native"]["ready_us"] = 0
        with self.assertRaisesRegex(ValueError, "zero denominator"):
            b.compare("a", 64, b.rows["a", 64, "Ours"])

    def test_release_integrity(self):
        with patch("hashlib.file_digest") as digest:
            digest.return_value.hexdigest.return_value = "wrong"
            with self.assertRaisesRegex(ValueError, "release.zip"):
                Baseline()

    @unittest.skipUnless((HERE / "evidence.zip").is_file(), "local raw backup unavailable")
    def test_local_backup(self):
        b = self.baseline
        self.assertEqual(b.verify_raw(), 184)
        b.host["results"][0]["sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "raw hash"):
            b.verify_raw()
