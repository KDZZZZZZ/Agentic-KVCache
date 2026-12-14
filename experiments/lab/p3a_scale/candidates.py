"""Three rotations of the P1 planners on the frozen P3a file workload."""

import argparse
import csv
import gzip
import inspect
import json
import platform
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]
import bench  # noqa: E402
import engine as lab  # noqa: E402
from candidate_eval.score import CANDIDATES  # noqa: E402
from check_algorithm_index import plugins  # noqa: E402
from p3a_scale import high  # noqa: E402

BASE = "e77b0d9308ae"
METHODS = high.POLICIES + CANDIDATES
REPEATS = 3
FIELDS = ("n repeat policy dispatch capacity J_us read_pages peak_pages initial_missing multi_job "
          "multi_missing partial_keep replans plan_cpu_ms logical_read_bytes process_read_bytes").split()


def require(ok, what):
    if not ok:
        raise ValueError(f"P3a mismatch: {what}")


def schedule():
    for rep in range(REPEATS):
        offset = rep * len(METHODS) // REPEATS
        for n in high.LEVELS:
            for name in METHODS[offset:] + METHODS[:offset]:
                yield n, rep, name


def frozen(ids, sizes, caps, storage):
    cfg = json.loads((HERE / "results" / BASE / "manifest.json").read_text())
    cfg["capacity"] = {int(k): v for k, v in cfg["capacity"].items()}
    require(lab.digest(cfg)[:12] == BASE, "reference manifest")
    require((ids, sizes, caps) == (cfg["ids"], cfg["pages"], cfg["capacity"]), "workload")
    paths = [Path(high.__file__), high.DATA, high.CAL, storage, high.RESOURCE / "replay.py",
             high.EXP / "prefix-study/prefix_solver.py", high.EXP / "redesign/cpu/scheduling_variants.py"]
    lookup = {path.name: path for path in paths}
    for name, sha in cfg["sha256"].items():
        require(lab.sha(lookup.get(name, lab.methods.ARCHIVE / name)) == sha, name)
    return cfg


def planners():
    paths = plugins()
    sources, decide = {}, {}
    for name in METHODS:
        path = paths[name] if name in CANDIDATES else None
        sources[name] = lab.sources(name, path)
        if path:
            decide[name] = lab.plugin(path, sources[name][lab.relative(path)]).decide
        else:
            decide[name] = lambda jobs, cap, delta, key=name: lab.methods.decide(key, jobs, cap, delta)
    return sources, decide


@contextmanager
def binding(name, decide):
    if name in high.POLICIES:
        yield name
    else:
        def choose(_name, jobs, capacity, delta):
            return decide(tuple(jobs), capacity, delta)

        with patch.object(lab.simulator, "decide", choose):
            yield "Ours"


def validate(row, case, traces, sizes, cap, cfg, decide):
    n, _, name = case
    dispatch = name if name in high.POLICIES else "Ours"
    require((row["n"], row["repeat"], row["policy"]) == case, "case")
    require((row["dispatch"], row["capacity"]) == (dispatch, cap), "execution")
    require(all(row[k] == v for k, v in high.metrics(row, n, cap).items()), "metrics")
    plans = [e for e in row["events"] if e["event"] == "plan"]
    hot = high.warm(sizes[:n], cap)
    require(plans[0]["pending"] == list(range(n)) and plans[0]["jobs"] == [
        [t.pages, h, t.gap, t.estimate] for (t,), h in zip(traces[:n], hot)
    ], "initial state")
    for event in plans:
        plan = decide(tuple(map(tuple, event["jobs"])), event["cap"], cfg["calibration"])
        require([event["pending"][j] for j in plan.order] == event["order"]
                and list(plan.keep) == event["keep"], f"planner {name}")
    resumed = {e["i"]: (e["due"], e["resident"]) for e in row["events"] if e["event"] == "resume"}
    require(resumed == {i: (traces[i][0].gap, sizes[i]) for i in range(n)}, "resumes")
    batches = [b["pages"] for b in row["delivery"]]
    require(all(0 < k <= cfg["batch"] for k in batches), "batch size")
    require(row["read_pages"] == sum(batches) == sum(sizes[:n]) - cap + row["evicted_pages"], "reads")
    require(row["logical_read_bytes"] == sum(batches) * cfg["page_bytes"], "bytes")
    for kind in ("read_start", "read_complete"):
        require([e["pages"] for e in row["events"] if e["event"] == kind] == batches, kind)


def save(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    with gzip.open(tmp, "wt", encoding="utf8") as stream:
        json.dump(dict(row=row, checksum=lab.digest([path.stem, row])), stream, allow_nan=False)
    tmp.replace(path)


def load(path):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        item = json.load(stream)
    require(item["checksum"] == lab.digest([path.stem, item["row"]]), path.name)
    return item["row"]


def compare(rows):
    values = {(r["n"], r["repeat"], r["policy"]): r["J_us"] for r in rows}
    require(len(values) == len(rows) and set(values) == set(schedule()), "coverage")
    for n in high.LEVELS:
        for name in METHODS:
            times = [values[n, i, name] for i in range(REPEATS)]
            for ref in high.POLICIES:
                if name == ref:
                    continue
                controls = [values[n, i, ref] for i in range(REPEATS)]
                yield dict(n=n, policy=name, control=ref, median_us=median(times), total_us=sum(times),
                           control_us=sum(controls), wins=sum(x < y for x, y in zip(times, controls)),
                           gain_pct=100 * (1 - sum(times) / sum(controls)) if sum(controls) else "")


def main(check=False, verify=False):
    if not __debug__:
        raise RuntimeError("Run without -O to retain the replay checks")
    ids, traces, sizes, caps = high.snapshot()
    cal = json.loads(high.CAL.read_text())
    sources, decide = planners()
    import replay

    replay.torch.set_num_threads(1)
    cfg = frozen(ids, sizes, caps, Path(inspect.getfile(replay.HiCacheFile)))
    require((platform.platform(), replay.torch.__version__) == (cfg["platform"], cfg["torch"]), "runtime")
    spec = dict(base=BASE, script=lab.sha(Path(__file__)), rotation=METHODS, repeats=REPEATS)
    records = {case: lab.digest([spec, case, sources[case[2]]]) for case in schedule()}
    manifest = dict(**spec, sources=sources, records=list(records.values()))
    out = HERE / "results" / lab.digest(manifest)[:12]
    paths = {case: HERE / "cache" / f"{key}.json.gz" for case, key in records.items()}
    missing = [case for case, path in paths.items() if not path.exists()]
    print(out, "cases", len(paths), "missing", len(missing), flush=True)
    if check:
        for n, cap in caps.items():
            for name in METHODS:
                with binding(name, decide[name]) as dispatch:
                    result = high.simulate(traces[:n], cap, cfg["calibration"], dispatch, batch=cfg["batch"],
                                           profile="paired", mode="soft", actions=True, trace_plans=True)
                high.metrics(result, n, cap)
        print("DES checks passed")
        return
    if missing:
        require(not verify, "incomplete cache")
        scratch = Path(cfg["scratch"])
        if shutil.disk_usage(scratch.parent).free < sum(sizes) * cfg["page_bytes"] + 2**30:
            raise OSError("Insufficient room in the file pool")
        with replay.backing_files(scratch, sizes, cfg["page_bytes"], cal["model"]) as store:
            for n, rep, name in missing:
                with binding(name, decide[name]) as dispatch:
                    row = high.measure(replay, store, traces[:n], sizes[:n], caps[n], dispatch, cal)
                row.update(policy=name, dispatch=dispatch, repeat=rep)
                save(paths[n, rep, name], row)
                print(n, rep, name, row["J_us"], row["read_pages"], flush=True)
    require(planners()[0] == sources and lab.sha(Path(__file__)) == spec["script"], "source drift")
    rows = []
    for case, path in paths.items():
        row = load(path)
        validate(row, case, traces, sizes, caps[case[0]], cfg, decide[case[2]])
        rows.append(dict(record=records[case], **{k: row[k] for k in FIELDS}))
    pairs = list(compare(rows))
    if not verify:
        out.mkdir(parents=True, exist_ok=True)
    manifest["files"] = {}
    for filename, table in (("summary.csv", rows), ("pairs.csv", pairs)):
        target = out / filename
        if not verify:
            bench.write_csv(target, table)
        with target.open(encoding="utf8", newline="") as stream:
            expected = [{k: "" if v is None else str(v) for k, v in r.items()} for r in table]
            require(list(csv.DictReader(stream)) == expected, filename)
        manifest["files"][filename] = lab.sha(target)
    if not verify:
        replay.write_json(out / "manifest.json", manifest)
    require(lab.digest(json.loads((out / "manifest.json").read_text())) == lab.digest(manifest),
            "saved manifest")
    print("Verified", len(rows), "trials and", len(pairs), "pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="Check runtime and DES only")
    modes.add_argument("--verify", action="store_true", help="Audit completed traces without file replay")
    main(**vars(parser.parse_args()))
