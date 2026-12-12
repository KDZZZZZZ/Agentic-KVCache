"""Verify the Copilot adapter and its frozen data without raw downloads."""

import gzip
import json
import statistics
import unittest
from datetime import datetime, timedelta, timezone

import copilot as cp


def turn(edges=6):
    def stamp(s):
        return (datetime(2026, 6, 5, tzinfo=timezone.utc) + timedelta(seconds=s)).isoformat()

    return dict(
        llm_calls=[
            dict(timestamp=stamp(i * 4), duration_ms=1000, model="A", result="Success",
                 initiator_type="agent", tokens=dict(prompt=6400, cached=5800), message_id="x")
            for i in range(edges + 1)
        ],
        tool_batches=[
            dict(timestamp=stamp(i * 4 + 2), duration_ms=500, function_calls=[{}],
                 request_id="x", result="Success")
            for i in range(edges)
        ],
    )


class CopilotTest(unittest.TestCase):
    def test_start_time_and_cached_volume(self):
        t = turn()
        found = cp.sequences(t)
        self.assertEqual(found["idle_90"], ((90, 3000000, 1000000, False, False),) * 6)
        self.assertEqual(found["contained_90"][0][1], 500000)
        self.assertNotIn("idle_full", found)
        t["llm_calls"][1]["tokens"]["cached"] = 6400
        self.assertEqual(cp.sequences(t)["idle_90"], found["idle_90"])
        t["llm_calls"][1]["tokens"]["cached"] = 5759
        self.assertNotIn("idle_90", cp.sequences(t))

    def test_no_stitching(self):
        for kind, changes in [
            ("llm_calls", dict(model="B")), ("llm_calls", dict(initiator_type="user")),
            ("llm_calls", dict(duration_ms=4000)), ("tool_batches", dict(request_id="y")),
            ("tool_batches", dict(function_calls=[])), ("tool_batches", dict(result="Failure")),
            ("tool_batches", dict(duration_ms=60001)), ("tool_batches", dict(timestamp=None)),
        ]:
            with self.subTest(changes=changes):
                t = turn(10)
                t[kind][5].update(changes)
                self.assertNotIn("idle_90", cp.sequences(t))

    def test_batch_overlaps_and_duplicates(self):
        t = turn()
        t["tool_batches"][0]["duration_ms"] = 2500
        found = cp.sequences(t)
        self.assertNotIn("contained_90", found)
        self.assertTrue(found["idle_90"][0][4])
        t["tool_batches"].append(t["tool_batches"][0])
        self.assertNotIn("idle_90", cp.sequences(t))

    def test_artifact(self):
        path = cp.HERE / "copilot.json.gz"
        manifest = json.loads((cp.HERE / "copilot.manifest.json").read_text())
        self.assertEqual(cp.sha(path), manifest.pop("file_sha256"))
        with gzip.open(path, "rt") as f:
            data = json.load(f)
        sets = data.pop("sets")
        self.assertEqual(data, manifest)
        self.assertEqual(set(sets), set(cp.SPLITS))
        seen: set[str] = set()
        cal = [r for s in sets["cal"] for r in s["records"]]
        for sessions in sets.values():
            self.assertEqual(len(sessions), 1024)
            for s in sessions:
                self.assertRegex(s["session_id"], r"^[0-9a-f]{64}$")
                self.assertNotIn(s["session_id"], seen)
                seen.add(s["session_id"])
                self.assertEqual(len(s["records"]), 6)
                for r in s["records"]:
                    self.assertEqual(set(r), {"n_pages", "gap_us", "use_us", "u_hat_us"})
                    self.assertTrue(all(type(v) is int and v > 0 for v in r.values()))
                    self.assertLessEqual(r["gap_us"], 60000000)
                    self.assertEqual(r["u_hat_us"], data["u_hat_by_bucket"][str(cp.bucket(r["n_pages"]))])
        for b in range(3):
            rows = [r for r in cal if cp.bucket(r["n_pages"]) == b] or cal
            self.assertEqual(data["u_hat_by_bucket"][str(b)], round(statistics.median(r["use_us"] for r in rows)))


if __name__ == "__main__":
    unittest.main()

