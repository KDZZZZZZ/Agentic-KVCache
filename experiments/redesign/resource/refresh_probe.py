"""Post-hoc P3a comparison on both tight snapshots, using all six execution orders."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
import json
from pathlib import Path
import random
from statistics import median
import sys
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cpu"))
from refresh_eval import (  # noqa: E402
    OUT, cpu, digest, original, prefix_solver, scheduling_variants, simulator,
)

ARMS = ("v1", "guard+refresh+order", "CacheWise")
DEFAULT = HERE / "results/refresh"


def compare(out):
    design = json.loads((out / "manifest.json").read_text())
    blocks = {}
    rows = []
    for r in map(json.loads, (out / "runs.jsonl").read_text().splitlines()):
        assert r["config_hash"] == design["config_hash"]
        block = blocks.setdefault((r["pack"], r["repeat"]), {})
        assert r["policy"] not in block and len(block) == r["position"]
        assert design["orders"][r["pack"]][r["repeat"]][r["position"]] == r["policy"]
        block[r["policy"]] = r
        resumes = [e for e in r["events"] if e["event"] == "resume"]
        assert len(resumes) == 12 and r["J_us"] == sum(e["at"]-e["due"] for e in resumes)
        assert r["read_pages"] == sum(b["pages"] for b in r["delivery_batches"])
        rows.append({k: r[k] for k in ("pack", "repeat", "position", "policy", "J_us", "max_us",
                                        "read_pages", "evicted_pages", "replans", "plan_cpu_ms", "get_us")})
    assert len(rows) == 36 and len(blocks) == 12
    cpu.write_csv(out / "runs.csv", rows)
    results = []
    for pack in ("test1", "test2"):
        groups = [blocks[pack, i] for i in range(6)]
        assert {tuple(g) for g in groups} == set(permutations(ARMS))
        for control in (ARMS[0], ARMS[2]):
            d = [g[ARMS[1]]["J_us"] - g[control]["J_us"] for g in groups]
            results.append(dict(pack=pack, control=control, wins=sum(x < 0 for x in d), ties=d.count(0),
                                losses=sum(x > 0 for x in d), median_delta_us=median(d),
                                min_delta_us=min(d), max_delta_us=max(d),
                                median_relative_pct=median(100*x/g[control]["J_us"] for x, g in zip(d, groups)),
                                median_read_delta=median(g[ARMS[1]]["read_pages"]-g[control]["read_pages"]
                                                         for g in groups)))
    cpu.write_csv(out / "pairs.csv", results)
    for r in results:
        print(r)


def run(out):
    import replay

    base = HERE / "results"
    manifest = json.loads((base / "run_manifest.json").read_text())
    cal = json.loads((base / "calibration.json").read_text())
    workload = HERE.parent / "data/lmcache.json.gz"
    assert digest(workload) == manifest["workload_sha256"]
    assert replay.simulate is simulator.simulate
    reference = json.loads((OUT / "manifest.json").read_text())
    hashes = {}
    for module in (prefix_solver, simulator, scheduling_variants, original, cpu):
        hashes[module.__name__] = digest(module.__file__)
        assert hashes[module.__name__] == reference["source_sha256"][module.__name__]
    for path in [Path(replay.__file__), *[cpu.ARCHIVE / (f + ".py") for f in
                 ("page", "policies", "paper_policies", "paper_disk", "native_disk")]]:
        assert digest(path) == manifest["source_sha256"][path.name]
    _, packs = cpu.load_dataset(workload)
    cap, rate = manifest["capacities"]["tight"], cal["baseline_page_us"]
    scratch = Path(cal["scratch"])
    assert (cap, rate, cal["anchor_batch"]) == (992, 8796, 16)
    assert scratch.is_dir() and scratch.is_relative_to("/mnt/e")
    orders = {}
    for pack in ("test1", "test2"):
        orders[pack] = list(permutations(ARMS))
        random.Random("P3a-refresh-" + pack).shuffle(orders[pack])
    design = dict(orders=orders, original=manifest["config_hash"], source_sha256=hashes,
                  driver_sha256=digest(__file__), cpu_manifest_sha256=digest(OUT / "manifest.json"),
                  calibration_sha256=digest(base / "calibration.json"), torch=replay.torch.__version__,
                  batch=16, page_us=rate, capacity=cap, page_bytes=cal["page_bytes"], scratch=str(scratch))
    key = hashlib.sha256(json.dumps(design, sort_keys=True).encode()).hexdigest()
    db = out / "runs.jsonl"
    done = set()
    if db.exists():
        for r in map(json.loads, db.read_text().splitlines()):
            assert r["config_hash"] == key
            done.add((r["pack"], r["repeat"], r["policy"]))
    replay.write_json(out / "manifest.json", dict(design, config_hash=key))
    replay.torch.set_num_threads(1)
    for pack, permutations_for_pack in orders.items():
        traces = [[s[3]] for s in packs[pack][:12]]
        sizes = [t[0].pages for t in traces]
        pending = []
        for rep, order in enumerate(permutations_for_pack):
            count = sum((pack, rep, p) in done for p in order)
            if count == 0:
                pending.append((rep, order))
            elif count != 3:
                raise RuntimeError("Incomplete block. Preserve these records and use a new --out")
        if not pending:
            continue
        print("preparing", pack, sum(sizes), "pages", flush=True)
        with replay.backing_files(scratch, sizes, cal["page_bytes"], cal["model"]) as store:
            for rep, order in pending:
                for pos, arm in enumerate(order):
                    new = arm == ARMS[1]
                    policy = "CacheWise" if arm == "CacheWise" else "Ours"
                    solver = prefix_solver if new else original
                    with patch.object(scheduling_variants, "solve_with_prefixes", solver.solve_with_prefixes), \
                            ThreadPoolExecutor(max_workers=1) as lane:
                        driver = replay.RealDriver(*store, sizes, cap, lane, page_bytes=cal["page_bytes"],
                                                   measure_delivery=True)
                        result = simulator.simulate(
                            traces, cap, rate, policy, batch=16, mode="soft", profile="paired",
                            actions=True, driver=driver, refresh_on_return=new,
                            respect_order=new)
                        end = time.time_ns()
                        origin = end - (time.monotonic_ns() - driver.origin)
                        assert driver.reads == result["read_pages"] and not any(driver.bufs)
                        assert result["recoveries"] == 12 and result["peak_pages"] <= cap
                        row = dict(pack=pack, repeat=rep, position=pos, policy=arm, config_hash=key,
                                   start_ns=origin, end_ns=end, delivery_batches=driver.delivery,
                                   get_us=sum(b["get_us"] for b in driver.delivery), **result)
                        del driver
                    with db.open("a") as f:
                        f.write(json.dumps(row, separators=(",", ":")) + "\n")
                    print(pack, rep, pos, arm, result["J_us"], result["read_pages"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        run(args.out)
    compare(args.out)
