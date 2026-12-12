"""Decompose measured P3a refresh waits into overlap with this or another request's I/O."""
import gzip
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path

from analyze import write_csv
from diagnose import PARTS, Turn, audit, warm

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results/refresh"


def main():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    original = json.loads((ROOT.parent / "run_manifest.json").read_text())
    workload = HERE.parent / "data/lmcache.json.gz"
    assert sha256(workload.read_bytes()).hexdigest() == original["workload_sha256"]
    assert manifest["original"] == original["config_hash"]
    assert sha256((HERE / "refresh_probe.py").read_bytes()).hexdigest() == manifest["driver_sha256"]
    with gzip.open(workload, "rt") as f:
        sets = json.load(f)["sets"]
    totals, details = [], []
    for r in map(json.loads, (ROOT / "runs.jsonl").read_text().splitlines()):
        assert r["config_hash"] == manifest["config_hash"]
        turns = [s["records"][3] for s in sets[r["pack"]][:12]]
        traces = [[Turn(t["n_pages"], t["gap_us"], t["u_hat_us"], t["use_us"])] for t in turns]
        hot = warm([t["n_pages"] for t in turns], manifest["capacity"])
        waits, reads = audit(r, traces, hot)
        assert abs(sum(v["get_us"] for v in reads.values()) - r["get_us"]) < 0.01
        key = {k: r[k] for k in ("pack", "repeat", "position", "policy")}
        details.extend(dict(**key, **w) for w in waits)
        starts = (e for e in r["events"] if e["event"] == "read_start")
        groups = [(i, sum(e["pages"] for e in events)) for i, events in groupby(starts, key=lambda e: e["i"])]
        totals.append(dict(**key, J_us=r["J_us"], get_us=r["get_us"], pages=r["read_pages"],
                           read_groups=json.dumps(groups), **{k: sum(w[k] for w in waits) for k in PARTS}))
    assert len(totals) == 36 and len(details) == 432
    write_csv(ROOT / "waits.csv", details)
    write_csv(ROOT / "parts.csv", totals)


if __name__ == "__main__":
    main()
