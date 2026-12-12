"""Check holdout hashes, data leakage, calibration, selection and CPU compatibility."""

import csv
import json
import sys
import unittest

import holdout as h

sys.path.insert(0, str(h.BASE.parent / "cpu"))
from run import load_dataset  # noqa: E402


class HoldoutTests(unittest.TestCase):
    def test_packs(self):
        for stem, counts in (
            ("freeinference", (64, 128, 128, 129)),
            ("tracelab", (64, 128, 128, 308)),
            ("copilot", (1024, 1024, 1024, 1024)),
        ):
            with self.subTest(stem=stem):
                target = h.TARGET / f"{stem}.json.gz"
                doc, packs = load_dataset(target)
                manifest = json.loads((h.TARGET / f"{stem}.manifest.json").read_text(encoding="utf8"))
                self.assertEqual(manifest.pop("file_sha256"), h.cp.sha(target))
                self.assertEqual(manifest, {k: v for k, v in doc.items() if k != "sets"})
                self.assertEqual(
                    tuple(len(packs[k]) for k in ("cal", "test1", "test2", "test3")), counts
                )
                parent, digest = h.parent("copilot" if stem == "copilot" else stem + "_xl")
                self.assertEqual(digest, doc["parent_sha256"])
                self.assertEqual(parent["sets"]["cal"], doc["sets"]["cal"])
                self.assertEqual(parent["u_hat_by_bucket"], doc["u_hat_by_bucket"])
                with (h.TARGET / f"{stem}.profiles.csv").open(encoding="utf8") as f:
                    self.assertEqual(
                        list(csv.DictReader(f)),
                        [{k: str(v) for k, v in row.items()} for row in h.profiles(doc)],
                    )
                for pack in doc["sets"].values():
                    for session in pack:
                        self.assertEqual(len(session["records"]), 6)
                        for r in session["records"]:
                            self.assertEqual(
                                r["u_hat_us"], doc["u_hat_by_bucket"][str(h.cp.bucket(r["n_pages"]))]
                            )

    def test_xl_exclusions(self):
        for stem in h.XL:
            frozen = h.read(h.TARGET / f"{stem}.json.gz")
            self.assertEqual(h.expanded(stem), frozen)
            original = h.read(h.BASE / f"{stem}.json.gz")["sets"]
            expanded = h.read(h.HERE / f"{stem}_xl.json.gz")["sets"]["test1"]
            seen = h.session_ids(s for pack in original.values() for s in pack)
            seen.update(h.session_ids(expanded[:128]))
            formal = [s for k, pack in frozen["sets"].items() if k != "cal" for s in pack]
            self.assertEqual(formal, [s for s in expanded if s["session_id"] not in seen])

    def test_copilot_by_date(self):
        doc = h.read(h.TARGET / "copilot.json.gz")
        previous = h.read(h.HERE / "copilot.json.gz")
        excluded = h.session_ids(s for pack in previous["sets"].values() for s in pack)
        for day in h.DAYS:
            split = f"test{day}"
            meta = doc["partitions"][split]
            self.assertEqual(meta["partition"], h.cp.archive(day).name)
            self.assertEqual(doc["hashes"][meta["partition"]], h.cp.SHA[day])
            ids = [s["session_id"] for s in doc["sets"][split]]
            self.assertFalse(excluded.intersection(ids))
            self.assertEqual(ids, sorted(ids))
            self.assertEqual(meta["all_prior_id_matches"], 0)
            self.assertEqual(meta["eligible_after_exclusions"], meta["eligible_by_mode"]["idle_90"])
            self.assertTrue(
                all(0 < row["gap_us"] <= 60_000_000 for s in doc["sets"][split] for row in s["records"])
            )

    def test_selection_counts(self):
        doc = h.read(h.TARGET / "copilot.json.gz")
        stats = json.loads((h.TARGET / "copilot.sensitivity.json").read_text(encoding="utf8"))
        for day, counts in zip(h.DAYS, stats, strict=True):
            split = f"test{day}"
            meta = doc["partitions"][split]
            self.assertEqual(counts["partition"], meta["partition"])
            self.assertEqual(counts["verified_test_ids"], len(doc["sets"][split]))
            self.assertEqual(counts["both_capped"], meta["eligible_by_mode"]["idle_90"])
            self.assertEqual(counts["uncapped_transitions"], counts["uncapped"] * h.cp.DEPTH)
            self.assertLessEqual(counts["long_gap_us"], counts["total_gap_us"])
            for field in ("batch_capped_only", "gap_capped_only"):
                self.assertLessEqual(counts["both_capped"], counts[field])
                self.assertLessEqual(counts[field], counts["uncapped"])

    def test_uncapped_windows(self):
        from datetime import datetime, timedelta, timezone

        def stamp(seconds):
            return (datetime(2026, 6, 1, tzinfo=timezone.utc) + timedelta(seconds=seconds)).isoformat()

        times = [0, 62, 66, 70, 74, 78, 82, 86]
        calls = [
            dict(
                timestamp=stamp(t),
                duration_ms=1000,
                model="m",
                result="Success",
                initiator_type="agent",
                message_id="id",
                tokens=dict(prompt=6400, cached=5760),
            )
            for t in times
        ]
        batches = [
            dict(
                timestamp=stamp(t + 2),
                duration_ms=500,
                result="Success",
                function_calls=[{}],
                request_id="id",
            )
            for t in times[:-1]
        ]
        turn = dict(llm_calls=calls, tool_batches=batches)
        windows = list(h.gap_windows(turn))
        self.assertEqual(len(windows), 2)
        self.assertEqual(windows[0][0], (61_000_000, 500_000))
        self.assertEqual([g for g, _ in windows[1]], [r[1] for r in h.cp.sequences(turn)["idle_90"]])
        calls[3]["result"] = "Failure"
        self.assertFalse(list(h.gap_windows(turn)))


if __name__ == "__main__":
    unittest.main()
