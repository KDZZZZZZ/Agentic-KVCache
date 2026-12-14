"""Read the immutable P3-v1 reports without importing the live experiment code."""

import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent


def _check(ok, message):
    if not ok:
        raise ValueError(f"P3-v1: {message}")


def _digest(stream):
    with stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _csv(data):
    return list(csv.DictReader(data.decode("utf-8").splitlines()))


def _validate(stage, size, row, ref):
    for field in (("input",) if stage == "a" else ("input", "warm", "outputs")):
        _check(isinstance(ref[field], str) and len(ref[field]) == 64 and
               row.get(field) == ref[field], f"{stage}/{size}: {field} mismatch")
    _check(type(row.get("n")) is int and row["n"] == size * 6, "incomplete six turns")
    last = 0
    for field in ("ready_us", "admission_us") + (("first_us",) if stage == "b" else ()):
        _check(type(row.get(field)) is int and row[field] >= last, f"invalid {field}")
        last = row[field]


class Baseline:
    def __init__(self, home=HERE):
        self.home = Path(home)
        self.lock = lock = json.loads((self.home / "lock.json").read_text(encoding="utf-8"))
        _check(lock["version"] == "P3-v1" and lock["sizes"] == [64, 128, 256] and
               lock["policies"] == ["Ours", "MDD", "CacheWise", "TripleKV", "Native"] and
               lock["turns"] == 6 and lock["repeat"] == 0, "invalid lock")
        self.release = self._archive("release")
        with ZipFile(self.release) as z:
            self.host = host = json.loads(z.read("reports/local_lru_host.json"))
            self.gpu = gpu = json.loads(z.read("reports/local_lru_first_manifest.json"))
            profile = z.read("reports/local_profile.json")
            self.profile = json.loads(profile)
            host_csv = _csv(z.read("reports/local_lru_host.csv"))
            summary = z.read("reports/local_lru_first_summary.csv")

        options = gpu["options"]
        _check(hashlib.sha256(summary).hexdigest() == gpu["summary"], "summary hash")
        _check(hashlib.sha256(profile).hexdigest() == host["profile"] ==
               options["profile"]["sha256"], "profile hash")
        for field in ("page_us", "hold_us"):
            _check(host[field] == options["profile"][field] == self.profile[field] > 0, field)
        _check(host["max_running"] == options["max_running"] == lock["max_running"] and
               options["admission"] == lock["admission"] and host["demand_first"], "protocol")
        for field in ("pack", "tier", "reclaim"):
            _check(host[field] == lock[field], field)

        self.rows: dict[tuple[str, int, str], dict] = {}
        for row, line in zip(host["results"], host_csv, strict=True):
            _check({k: str(v) for k, v in row.items()} == line, "host CSV mismatch")
            _check(row["available_pages"] == 320 and row["peak_running"] <= lock["max_running"]
                   and row["admission_us"] - row["ready_us"] == row["queue_us"], "host capacity/time")
            self._add("a", row)
        _check(len(gpu["runs"]) == 15, "run count")
        for line in _csv(summary):
            run = gpu["runs"][line["run"]]
            _check(line["cohort"] == "all" and run["backend"] == "sglang", "GPU protocol")
            for field in ("pack", "tier", "reclaim", "repeat"):
                _check(run[field] == lock[field], field)
            _check(all(str(run[k]) == line[k] for k in run.keys() & line.keys()), "run mismatch")
            times = {k: int(line[k]) for k in ("n", "ready_us", "admission_us", "first_us")}
            self._add("b", line | run | times)

        _check(len(self.rows) == 30, "incomplete reports")
        for size in lock["sizes"]:
            ref = self.rows["b", size, "Ours"]
            for stage in ("a", "b"):
                for policy in lock["policies"]:
                    _validate(stage, size, self.rows[stage, size, policy], ref)

    def _archive(self, name):
        path = self.home / f"{name}.zip"
        spec = self.lock[name]
        _check(path.stat().st_size == spec["bytes"] and
               _digest(path.open("rb")) == spec["sha256"], f"{name}.zip size/hash mismatch")
        return path

    def _add(self, stage, row):
        size, policy = row["size"], row["policy"]
        key = (stage, size, policy)
        _check(size in self.lock["sizes"] and policy in self.lock["policies"]
               and key not in self.rows, f"unexpected or duplicate {key}")
        reclaim = "lru" if policy in ("Ours", "MDD") else "plan"
        _check(row["effective_reclaim"] == reclaim and row["respect_order"] is (policy == "Ours"),
               f"policy protocol {key}")
        self.rows[key] = row

    def verify_raw(self):
        hashes = {"shared-host/" + r["log"]: r["sha256"] for r in self.host["results"]}
        for key, run in self.gpu["runs"].items():
            prefix = f"shared-six/{key}/{run['attempt']}/"
            hashes.update({prefix + k: v for k, v in run["raw"].items()})
        with ZipFile(self._archive("evidence")) as z:
            names = set(z.namelist())
            _check(len(names) == len(z.infolist()) and hashes.keys() <= names and
                   len(hashes) == 105, "missing or duplicate raw evidence")
            for name, expected in hashes.items():
                _check(_digest(z.open(name)) == expected, f"raw hash {name}")
            return len(names)

    def compare(self, stage, size, row):
        _check(stage in ("a", "b") and type(size) is int and size in self.lock["sizes"],
               "invalid stage/size")
        _validate(stage, size, row, self.rows[stage, size, "Ours"])
        metric = "ready_us" if stage == "a" else "first_us"
        result = []
        for policy in self.lock["policies"]:
            base = self.rows[stage, size, policy]
            _check(base[metric] > 0, f"zero denominator for {policy}")
            result.append(dict(
                stage=stage, size=size, baseline=policy, metric=metric,
                candidate_us=row[metric], baseline_us=base[metric],
                gain_pct=round(100 * (1 - row[metric] / base[metric]), 4),
                candidate_ready_us=row["ready_us"], baseline_ready_us=base["ready_us"],
                candidate_admission_us=row["admission_us"], baseline_admission_us=base["admission_us"],
            ))
        return result
