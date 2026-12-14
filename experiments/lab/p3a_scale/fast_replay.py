"""Balanced 128-session HiCacheFile rerun with exact planner and GET timings."""

import argparse
import csv
import hashlib
import inspect
import json
import platform
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from time import monotonic_ns
from types import ModuleType
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p3a_scale import candidates as c  # noqa: E402
from p3a_scale.candidates import HERE, high, lab, require  # noqa: E402

N = 128
METHODS = ("MDD-Base", "Ours", "Lazy-Prefix")
PREVIOUS = HERE / "results/b0e23345d0f4"
SIM_BLOB = "258cb11a8bd9cc0ec755560d9f255d58dec6a083"


def schedule():
    for rep in range(len(METHODS)):
        for name in METHODS[rep:] + METHODS[:rep]:
            yield N, rep, name


def original(cfg):
    """Pin the same engine even if the live CPU simulator has since evolved."""
    path = lab.methods.ARCHIVE / "simulator.py"
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != cfg["sha256"][path.name]:
        source = subprocess.check_output(
            ["git", "-c", f"safe.directory={lab.ROOT}", "cat-file", "blob", SIM_BLOB], cwd=lab.ROOT
        )
    require(hashlib.sha256(source).hexdigest() == cfg["sha256"][path.name], "frozen simulator")
    module = ModuleType("original_simulator")
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def inputs():
    ids, traces, sizes, caps = high.snapshot()
    cfg = json.loads((HERE / "results" / c.BASE / "manifest.json").read_text())
    cfg["capacity"] = {int(k): v for k, v in cfg["capacity"].items()}
    require(lab.digest(cfg)[:12] == c.BASE, "reference manifest")
    require((ids, sizes, caps) == (cfg["ids"], cfg["pages"], cfg["capacity"]), "workload")
    previous = json.loads((PREVIOUS / "manifest.json").read_text())
    require(lab.sha(PREVIOUS / "summary.csv") == previous["files"]["summary.csv"], "old measurements")
    paths = [Path(high.__file__), high.DATA, high.CAL, high.RESOURCE / "replay.py",
             high.EXP / "prefix-study/prefix_solver.py", high.EXP / "redesign/cpu/scheduling_variants.py"]
    lookup = {p.name: p for p in paths}
    for name, sha in cfg["sha256"].items():
        if name not in ("simulator.py", "hicache_storage.py"):
            require(lab.sha(lookup.get(name, lab.methods.ARCHIVE / name)) == sha, name)
    plugin = HERE.parent / "planners/Lazy-Prefix.py"
    sources = {m: lab.sources(m, plugin if m == "Lazy-Prefix" else None) for m in METHODS}
    for name, files in sources.items():
        files[lab.relative(lab.methods.ARCHIVE / "simulator.py")] = cfg["sha256"]["simulator.py"]
        require(files == previous["sources"][name], f"P1 source {name}")
    lazy = lab.plugin(plugin, sources["Lazy-Prefix"][lab.relative(plugin)]).decide
    decide = {name: (lambda j, m, d, key=name: lab.methods.decide(key, j, m, d)) for name in METHODS}
    decide["Lazy-Prefix"] = lazy
    spec = dict(base=c.BASE, sources=sources, methods=METHODS, n=N, rotation=list(schedule()),
                script=lab.sha(Path(__file__)), helpers=lab.sha(Path(c.__file__)))
    return cfg, traces, sizes, original(cfg), decide, spec


def measure(replay, store, traces, sizes, cap, sim, decide, case):
    """Observe clocks from RealDriver itself. Keep setup reads outside the timer."""
    import paper_disk
    from paper_disk import RealDriver

    _, rep, name = case
    dispatch = "Ours" if name == "Lazy-Prefix" else name
    verified = paper_disk.verified
    plans, gets = [], []
    origin = None

    class TimedDriver(RealDriver):
        def setup(self, hot):
            nonlocal origin
            super().setup(hot)
            origin = self.origin

        def complete(self):
            _, submitted, started = self.future.result()
            super().complete()
            self.delivery[-1].update(submit_ns=submitted - self.origin, start_ns=started - self.origin)

    def observe_get(*args):
        a, b = verified(*args)
        if origin is not None:
            gets.append([a - origin, b - origin])
        return a, b

    def plan(policy, jobs, capacity, delta):
        assert origin is not None
        start = monotonic_ns()
        result = decide[name](tuple(jobs), capacity, delta)
        plans.append([start - origin, monotonic_ns() - origin])
        return result

    with (patch.object(sim, "decide", plan), patch.object(high, "simulate", sim.simulate),
          patch.object(replay, "RealDriver", TimedDriver), patch.object(paper_disk, "verified", observe_get)):
        row = high.measure(replay, store, traces, sizes, cap, dispatch, json.loads(high.CAL.read_text()))
    row.update(policy=name, dispatch=dispatch, repeat=rep, get_ns=gets, plan_ns=plans)
    return row


def decompose(row):
    """Partition request-wait intervals, without counting planning twice during I/O."""
    waits = [(e["due"] * 1000, e["at"] * 1000) for e in row["events"] if e["event"] == "resume"]
    require(sum(end - due for due, end in waits) == row["J_us"] * 1000, "sum of waits")
    require(len(row["get_ns"]) == row["read_pages"] and len(row["plan_ns"]) == row["replans"], "counts")
    intervals = [(a, b, "plan") for a, b in row["plan_ns"]]
    cursor = 0
    for batch in row["delivery"]:
        submit, start = batch["submit_ns"], batch["start_ns"]
        visible = submit + round(batch["effective_us"] * 1000)
        intervals.append((submit, start, "queue"))
        pages = row["get_ns"][cursor:cursor + batch["pages"]]
        cursor += batch["pages"]
        require(round(batch["get_us"] * 1000) == sum(b - a for a, b in pages), "GET clock")
        require(round(batch["queue_us"] * 1000) == start - submit, "queue clock")
        for a, b in pages:
            intervals.extend([(start, a, "delivery"), (a, b, "get")])
            start = b
        intervals.append((start, visible, "delivery"))
    require(cursor == len(row["get_ns"]), "GET coverage")
    previous = 0
    weighted: Counter[str] = Counter()
    for a, b, key in sorted(intervals):
        require(previous <= a <= b, "overlapping clocks")
        previous = b
        weighted[key] += sum(max(0, min(b, end) - max(a, due)) for due, end in waits)
    weighted["other"] = row["J_us"] * 1000 - sum(weighted.values())
    require(weighted["other"] >= 0, "accounting")
    return {f"wait_{key}_us": weighted[key] / 1000 for key in ("plan", "queue", "get", "delivery", "other")}


def compare_plans(row, cfg, decide):
    # Cross-check every measured decision using both P1 implementations on the
    # same snapshot. Wall-clock arrivals may lead to different later snapshots.
    for event in row["events"]:
        if event["event"] == "plan":
            args = (tuple(map(tuple, event["jobs"])), event["cap"], cfg["calibration"])
            require(decide["Ours"](*args) == decide["Lazy-Prefix"](*args), "P1 planner mismatch")


def audit(row, case, traces, sizes, cfg, decide):
    c.validate(row, case, traces, sizes, cfg["capacity"][N], cfg, decide[case[2]])
    compare_plans(row, cfg, decide)
    return dict(**{k: row[k] for k in c.FIELDS}, **decompose(row),
                first_resume_us=min(e["at"] for e in row["events"] if e["event"] == "resume"),
                get_us=sum(b["get_us"] for b in row["delivery"]),
                max_batch_get_us=max(b["get_us"] for b in row["delivery"]))


def main(check=False, verify=False):
    if not __debug__:
        raise RuntimeError("Run without -O to retain checks")
    cfg, traces, sizes, sim, decide, spec = inputs()
    cap = cfg["capacity"][N]
    out = HERE / "results" / lab.digest(spec)[:12]
    records = {case: HERE / "cache" / (lab.digest([spec, case]) + ".json.gz") for case in schedule()}
    missing = [case for case, path in records.items() if not path.exists()]
    print(out, "remaining", len(missing), flush=True)
    if check or (missing and not verify):
        import replay

        replay.torch.set_num_threads(1)
        require(lab.sha(Path(inspect.getfile(replay.HiCacheFile))) == cfg["sha256"]["hicache_storage.py"],
                "storage backend")
        require((platform.platform(), replay.torch.__version__) == (cfg["platform"], cfg["torch"]), "runtime")
        # Resolve planner imports before starting any timed trial. No plan is reused.
        result = sim.simulate(traces, cap, cfg["calibration"], "Ours", batch=cfg["batch"],
                              profile="paired", mode="soft", actions=True, trace_plans=True)
        high.metrics(result, N, cap)
        compare_plans(result, cfg, decide)
        if check:
            print("Runtime and frozen DES checks passed")
            return
        scratch = Path(cfg["scratch"])
        require(shutil.disk_usage(scratch.parent).free > sum(sizes) * cfg["page_bytes"] + 2**30, "disk space")
        with replay.backing_files(scratch, sizes, cfg["page_bytes"], json.loads(high.CAL.read_text())["model"]) as store:
            for case in missing:
                row = measure(replay, store, traces, sizes, cap, sim, decide, case)
                c.save(records[case], row)
                print(case, row["J_us"], row["plan_cpu_ms"], flush=True)
    require(inputs()[-1] == spec, "source drift")
    rows = []
    for case, path in records.items():
        require(path.exists(), f"missing {case}")
        row = c.load(path)
        rows.append(dict(record=path.name.split(".")[0], **audit(row, case, traces, sizes, cfg, decide)))
    summary, manifest = out / "summary.csv", out / "manifest.json"
    if not verify:
        out.mkdir(exist_ok=True, parents=True)
        c.bench.write_csv(summary, rows)
    with summary.open(encoding="utf8", newline="") as stream:
        require(list(csv.DictReader(stream)) == [
            {k: "" if v is None else str(v) for k, v in r.items()} for r in rows
        ], "saved summary")
    spec["summary_sha256"] = lab.sha(summary)
    if not verify:
        manifest.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf8")
    require(lab.digest(json.loads(manifest.read_text())) == lab.digest(spec), "saved manifest")
    print("Verified", len(rows), "trials,", sum(r["replans"] for r in rows), "plans")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="WSL imports and simulation only")
    mode.add_argument("--verify", action="store_true", help="Audit local raw logs, no WSL needed")
    main(**vars(parser.parse_args()))
