"""CPU-only checks for the two new cohorts and the existing P3 roles."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from .baseline import Baseline, HERE
from .runner import digest
from .scale import INPUTS, METHODS, TIMEOUT, http_session, setup, validate
from .scale_report import backup, paired, check_client
from .runtime import sha, unpack


class Scale(unittest.TestCase):
    def test_cohorts_and_frozen_policy_roles(self):
        # Each archive owns the unified package, so load it in its own interpreter.
        for stage in ("a", "b"):
            subprocess.run([sys.executable, "-B", "-m", "p3_v1.test_scale", stage],
                           cwd=HERE.parent, check=True)

    def test_pairing_and_host_conservation(self):
        key = dict(stage="b", size=512, input=INPUTS[512][0])
        row = dict(input=key["input"], n=3072, ready_us=40, admission_us=60,
                   first_us=90, warm="a"*64, outputs="b"*64, decisions=100)
        validate(key, row)
        invalid: list[dict] = [dict(n=3071), dict(ready_us=61), dict(first_us=59), dict(outputs="c"*64),
                               dict(input="d"*64), dict(decisions=0)]
        for change in invalid:
            with self.assertRaises(ValueError):
                validate(key, row | change, row)
        key.update(stage="a", effective_reclaim="lru", respect_order=True)
        row.update(queue_us=20, available_pages=320, peak_running=16, written_pages=5107,
                   verified_pages=29614, effective_reclaim="lru", respect_order=True)
        validate(key, row)
        invalid = [dict(available_pages=319), dict(peak_running=17), dict(verified_pages=29613),
                   dict(written_pages=5106), dict(respect_order=False), dict(queue_us=19)]
        for change in invalid:
            with self.assertRaises(ValueError):
                validate(key, row | change)

    def test_pool_has_headroom(self):
        with patch.dict(sys.modules, aiohttp=unittest.mock.Mock()) as modules:
            http_session(1024)
            modules["aiohttp"].TCPConnector.assert_called_once_with(
                limit=1040, limit_per_host=0, keepalive_timeout=2)
            modules["aiohttp"].ClientTimeout.assert_called_once_with(total=TIMEOUT)

    def test_separate_control_and_primary_metrics(self):
        rows = [dict(stage=stage, size=n, policy=method, ready_us=i+1, first_us=7-i)
                for stage in ("a", "b") for n in INPUTS for i, method in enumerate(METHODS)]
        pairs = list(paired(rows))
        self.assertEqual(len(pairs), 72)
        for pair in pairs:
            self.assertEqual(pair["best_external"], "MDD" if pair["stage"] == "a" else "Native")
            self.assertEqual(pair["metric"], "ready_us" if pair["stage"] == "a" else "first_us")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            list(paired(rows[:-1]))
        cut = [dict(stage=stage, size=n, policy="RF-Cut", ready_us=1, first_us=2)
               for stage in ("a", "b") for n in INPUTS]
        supplemental = list(paired(rows + cut, "RF-Cut"))
        self.assertEqual(len(supplemental), 28)
        self.assertEqual({p["policy"] for p in supplemental}, {"RF-Cut"})
        self.assertEqual({p["reference"] for p in supplemental}, set(METHODS))
        self.assertEqual({p["gain_pct"] for p in supplemental if p["reference"] == "Rank-Frontier"
                          and p["stage"] == "a"}, {0.0})
        with self.assertRaises(ValueError):
            list(paired(rows + cut))
        with self.assertRaises(ValueError):
            list(paired(rows + cut[:-1] + cut[:1], "RF-Cut"))

    def test_independent_ttft_and_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "raw/requests.json"
            path.parent.mkdir()
            replies = [dict(rid=f"chain-s0-{i}", due=i*100, sent=i*100+1,
                            first=i*100+(9 if i else 99), finished=i*100+100) for i in range(7)]
            path.write_text(json.dumps(dict(replies=replies)))
            files = {"raw/requests.json": sha(path)}
            row = dict(n=6, first_us=54, ready_us=10, wait_during_get_us=3,
                       wait_during_publish_us=4, wait_outside_io_us=3)
            self.assertEqual(check_client(folder, files, row), (6, 1))
            with self.assertRaisesRegex(ValueError, "TTFT mismatch"):
                check_client(folder, files, row | dict(first_us=55))
            with patch("p3_v1.scale_report.ROOT", folder):
                dest = folder / "evidence.zip"
                backup(files, dest)
                backup(files, dest)
                with self.assertRaisesRegex(ValueError, "changed"):
                    backup({"raw/requests.json": "corrupted"}, dest)


def check_archive(stage):
    base = Baseline()
    with tempfile.TemporaryDirectory() as tmp:
        lab = unpack(base, stage, Path(tmp))
        sys.path.insert(0, str(lab))
        from unified.protocols.trial import engine, workload
        previous = json.loads((HERE.parents[1] / "time-domain/first-action/results" /
                               f"p3{stage}.json").read_bytes())
        check = unittest.TestCase()
        for label in METHODS:
            key, spec, _ = setup(base, stage, 512, label)
            check.assertEqual(key["respect_order"], label in ("Ours", "Rank-Frontier"))
            check.assertEqual(key["effective_reclaim"],
                              "plan" if label in ("Native", "TripleKV", "CacheWise") else "lru")
            check.assertEqual("rust" in key, label in base.lock["policies"])
            if label not in base.lock["policies"]:
                original = {k: key[k] for k in ("release", "binding", "stage", "plugin", "interface", "files")}
                check.assertEqual(digest(dict(original, version="P3-v1")),
                                  previous["results"][label + "/256"]["folder"])
        earlier = workload(dict(spec, size=256))
        check.assertEqual(engine.digest(earlier), base.rows[stage, 256, "Ours"]["input"])
        for size, (_, written, verified) in INPUTS.items():
            _, _, group = setup(base, stage, size, "Ours")
            cut, _, _ = setup(base, stage, size, "RF-Cut")
            check.assertNotIn("RF-Cut", METHODS)
            check.assertEqual((cut["effective_reclaim"], cut["respect_order"]), ("lru", True))
            check.assertIn("Rank-Frontier.py", cut["files"])
            check.assertEqual(group["sessions"][:earlier["size"]], earlier["sessions"])
            check.assertEqual(len({s["sid"] for s in group["sessions"]}), size)
            targets = [s["targets"] for s in group["sessions"]]
            check.assertEqual(sum(sum(t) for t in targets), verified)
            check.assertEqual(sum(t[0] + sum(max(0, b-a) for a,b in zip(t,t[1:])) for t in targets), written)
            earlier = group


if __name__ == "__main__":
    check_archive(sys.argv[1])
