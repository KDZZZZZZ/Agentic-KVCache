"""Audit completed real-read traces without importing Torch or repeating measurements."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

from high import CAL, DATA, EXP, HERE, LEVELS, POLICIES, RESOURCE, checksum, metrics, snapshot, warm


def audit(out: Path):
    cfg = json.loads((out / "manifest.json").read_text())
    cfg["capacity"] = {int(k): v for k, v in cfg["capacity"].items()}
    assert out.name == hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
    paths = [HERE / "high.py", CAL, DATA, EXP / "prefix-study/prefix_solver.py",
             EXP / "redesign/cpu/scheduling_variants.py", RESOURCE / "replay.py",
             EXP / "kv-replay/upstream/sglang/python/sglang/srt/mem_cache/hicache_storage.py"]
    by_name = {path.name: path for path in paths}
    for name, digest in cfg["sha256"].items():
        assert checksum(by_name.get(name, EXP / "kv-replay/kv_experiments" / name)) == digest, name
    ids, traces, sizes, caps = snapshot()
    assert cfg["ids"] == ids and cfg["pages"] == sizes
    with (out / "summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(LEVELS) * len(POLICIES) ** 2 == len(list(out.glob("*.json.gz")))
    scores = {}
    timings: dict[str, list[tuple[int, float, int]]] = {p: [] for p in POLICIES}
    for entry in rows:
        n, rep, policy = int(entry["n"]), int(entry["repeat"]), entry["policy"]
        with gzip.open(out / f"{n}-{rep}-{policy}.json.gz", "rt") as stream:
            r = json.load(stream)
        assert all(v == ("" if r[k] is None else str(r[k])) for k, v in entry.items())
        assert r["config"] == out.name and r["capacity"] == caps[n] == cfg["capacity"][n]
        assert all(r[k] == v for k, v in metrics(r, n, caps[n]).items())
        first = next(e for e in r["events"] if e["event"] == "plan")
        assert first["pending"] == list(range(n))
        assert first["jobs"] == [[t.pages, h, t.gap, t.estimate]
                                 for (t,), h in zip(traces[:n], warm(sizes[:n], caps[n]))]
        for e in r["events"]:
            if e["event"] == "resume":
                assert e["due"] == traces[e["i"]][0].gap and e["resident"] == sizes[e["i"]]
        batches = [b["pages"] for b in r["delivery"]]
        assert all(0 < k <= cfg["batch"] for k in batches)
        assert r["read_pages"] == sum(batches) == sum(sizes[:n]) - caps[n] + r["evicted_pages"]
        assert r["logical_read_bytes"] == sum(batches) * cfg["page_bytes"]
        for event in ("read_start", "read_complete"):
            assert [e["pages"] for e in r["events"] if e["event"] == event] == batches
        scores[n, rep, policy] = r["J_us"]
        if n == max(LEVELS):
            timings[policy].append((r["replans"], r["plan_cpu_ms"], r["read_pages"]))
    print("Largest snapshot (plans, planning ms, read pages)", timings)
    print("Guest process_read_bytes values", sorted({r["process_read_bytes"] for r in rows}))
    for n in LEVELS:
        groups = [[scores[n, i, p] for i in range(3)] for p in POLICIES]
        a, mdd, ours = groups
        print(n, "median J (s)", *(round(median(g)/1e6, 4) for g in groups),
              "pooled gain vs A / MDD (%)", *(round(100*(1-sum(ours)/sum(g)), 2) for g in [a, mdd]),
              "vs MDD by repeat (%)", *(round(100*(1-x/y), 2) for x, y in zip(ours, mdd)))


if __name__ == "__main__":
    audit(HERE / "results/e77b0d9308ae")
