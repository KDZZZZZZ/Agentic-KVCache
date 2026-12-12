"""Replay the same nested Copilot snapshots on one actual HiCacheFile read lane."""
import argparse
import csv
import gzip
import hashlib
import inspect
import json
import platform
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
RESOURCE = EXP / "redesign/resource"
DATA = HERE.parent / "datasets/holdout/copilot.json.gz"
CAL = RESOURCE / "results/calibration.json"
LEVELS = (12, 32, 64, 128)
POLICIES = ("A", "MDD-Base", "Ours")
SCALE = 128
sys.path.insert(0, str(EXP / "kv-replay/kv_experiments"))
sys.path.insert(0, str(RESOURCE))
from simulator import Turn, simulate, warm  # noqa: E402


def snapshot():
    with gzip.open(DATA, "rt") as stream:
        sets = json.load(stream)["sets"]
    sessions = sets["test1"][:max(LEVELS)]
    ids = [s["session_id"] for s in sessions]
    cal = sets["cal"]
    assert len(set(ids)) == max(LEVELS) and set(ids).isdisjoint(s["session_id"] for s in cal)

    def scaled(s, key):
        return max(1, round(s["records"][3][key] / SCALE))

    traces = [[Turn(*(scaled(s, key) for key in ("n_pages", "gap_us", "u_hat_us", "use_us")))]
              for s in sessions]
    sizes = [t[0].pages for t in traces]
    capacities = {}
    for n in LEVELS:
        groups = [sum(scaled(s, "n_pages") for s in cal[i:i+n])
                  for i in range(0, len(cal)-n+1, n)]
        cap = round(.55 * statistics.median(groups))
        assert max(sizes[:n]) <= cap < sum(sizes[:n])
        capacities[n] = cap
    return ids, traces, sizes, capacities


def metrics(result, n, cap):
    plans = [e for e in result["events"] if e["event"] == "plan"]
    resumes = [e for e in result["events"] if e["event"] == "resume"]
    assert len(resumes) == result["recoveries"] == n == len({e["i"] for e in resumes})
    assert result["J_us"] == sum(e["at"] - e["due"] for e in resumes)
    assert result["peak_pages"] <= cap and len(plans) == result["replans"]
    missing = [sum(j[0] > j[1] for j in p["jobs"]) for p in plans]
    return dict(initial_missing=missing[0], multi_missing=sum(k >= 2 for k in missing),
                multi_job=sum(len(p["jobs"]) >= 2 for p in plans),
                partial_keep=sum(any(0 < k < j[1] for k, j in zip(p["keep"], p["jobs"])) for p in plans))


def measure(replay, store, traces, sizes, cap, policy, cal):
    n = len(traces)
    with ThreadPoolExecutor(max_workers=1) as lane:
        lane.submit(lambda: None).result()
        driver = replay.RealDriver(*store, sizes, cap, lane, page_bytes=cal["page_bytes"],
                                   cold_hint=False, measure_delivery=True)
        result = simulate(traces, cap, cal["baseline_page_us"], policy, batch=cal["anchor_batch"],
                          profile="paired", mode="soft", actions=True, trace_plans=True, driver=driver)
        actual = replay.proc_reads()
        assert result["read_pages"] == driver.reads == sum(b["pages"] for b in driver.delivery)
        assert not any(driver.bufs) and len(driver.slots) == cap
        return dict(n=n, capacity=cap, policy=policy, **metrics(result, n, cap), **result,
                    logical_read_bytes=driver.reads * cal["page_bytes"], delivery=driver.delivery,
                    process_read_bytes=actual - driver.bytes0 if None not in (actual, driver.bytes0) else None)


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(check):
    ids, traces, sizes, caps = snapshot()
    cal = json.loads(CAL.read_text())
    assert sum(sizes) * cal["page_bytes"] < 5_000_000_000
    for n, cap in caps.items():
        hot = warm(sizes[:n], cap)
        print(n, "capacity", cap, "pages", sum(sizes[:n]), "initial missing",
              sum(a > b for a, b in zip(sizes, hot)), flush=True)

    import replay
    import scheduling_variants  # noqa: F401

    replay.torch.set_num_threads(1)
    archive = replay.ARCHIVE
    sources = [Path(__file__), RESOURCE / "replay.py", EXP / "prefix-study/prefix_solver.py",
               EXP / "redesign/cpu/scheduling_variants.py", DATA, CAL,
               Path(inspect.getfile(replay.HiCacheFile))]
    sources.extend(archive / (name + ".py") for name in
                   ("disk", "paper_disk", "native_disk", "page", "policies", "paper_policies", "simulator"))
    manifest = dict(sha256={p.name: checksum(p) for p in sources}, platform=platform.platform(),
                    torch=replay.torch.__version__, calibration=cal["baseline_page_us"],
                    batch=cal["anchor_batch"], page_bytes=cal["page_bytes"], scratch=cal["scratch"],
                    pack="test1", transition=4, scale=SCALE, ids=ids, pages=sizes, capacity=caps,
                    cold_hint=False, policies=POLICIES)
    key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:12]
    out = HERE / "results" / key
    print(out, flush=True)
    if check:
        for n, cap in caps.items():
            for policy in POLICIES:
                result = simulate(traces[:n], cap, cal["baseline_page_us"], policy, batch=cal["anchor_batch"],
                                  profile="paired", mode="soft", actions=True, trace_plans=True)
                metrics(result, n, cap)
        print("DES checks passed")
        return
    schedule = [(n, rep, policy, out / f"{n}-{rep}-{policy}.json.gz")
                for rep in range(len(POLICIES)) for n in LEVELS
                for policy in POLICIES[rep:] + POLICIES[:rep]]
    if any(not path.exists() for _, _, _, path in schedule):
        replay.write_json(out / "manifest.json", manifest)
        with replay.backing_files(Path(cal["scratch"]), sizes, cal["page_bytes"], cal["model"]) as store:
            for n, rep, policy, path in schedule:
                if path.exists():
                    continue
                row = measure(replay, store, traces[:n], sizes[:n], caps[n], policy, cal)
                row.update(repeat=rep, config=key)
                with gzip.open(path.with_suffix(".partial"), "wt") as stream:
                    json.dump(row, stream)
                path.with_suffix(".partial").replace(path)
                print(n, rep, policy, row["J_us"], row["read_pages"], flush=True)
    with (out / "summary.csv").open("w", newline="") as stream:
        fields = "n repeat policy capacity J_us read_pages peak_pages initial_missing multi_job multi_missing partial_keep replans plan_cpu_ms logical_read_bytes process_read_bytes".split()
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for n, rep, policy, path in schedule:
            with gzip.open(path, "rt") as handle:
                row = json.load(handle)
            assert (row["config"], row["n"], row["repeat"], row["policy"]) == (key, n, rep, policy)
            assert row["read_pages"] == sum(b["pages"] for b in row["delivery"])
            assert all(row[k] == v for k, v in metrics(row, n, caps[n]).items())
            writer.writerow(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="DES and runtime checks only")
    sys.path.insert(0, str(EXP / "redesign/cpu"))
    run(parser.parse_args().check)
