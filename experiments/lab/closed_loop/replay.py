"""Re-evaluate closed-loop execution against the archived six-turn controls."""

import argparse
import csv
import inspect
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import overview  # noqa: E402
import bench  # noqa: E402
import engine as e  # noqa: E402
import matrix  # noqa: E402
import quick_eval  # noqa: E402
import select_main  # noqa: E402


def config(priority="adaptive", protect=True, hold=True, growth=True):
    return dict(demand_priority=priority, respect_order=protect, adaptive_hold=hold, growth_admission=growth)


VARIANTS = {
    "Feedback": config(),
    "NoPriority": config(priority="plan"),
    "NoHold": config(hold=False),
    "NoGrowth": config(growth=False),
    "NoProtectionOnly": config(protect=False),
    "PriorityOnly": config(hold=False, growth=False),
    "GrowthOnly": config(priority="plan", hold=False),
    "HoldOnly": config(priority="plan", growth=False),
    "PlanProtected": config("plan", True, False, False),
    "PlanUnprotected": config("plan", False, False, False),
    "DemandProtected": config("demand", True, False, False),
    "DemandUnprotected": config("demand", False, False, False),
}
PANELS = ("P1a", "P1b", "P1c", "P1d")


def calibration():
    if select_main.verify_lock()["main"] != "Ours":
        raise ValueError("Unexpected calibration planner")
    controls = quick_eval.references()
    rule = select_main.RULE
    for data in select_main.SOURCES:
        seq, delta = select_main.calibration(data)
        for n in rule["n"]:
            for x in rule["capacities"]:
                cap = round(e.cpu.calibrated_capacity(seq, n) * x)
                case = dict(panel="cal", dataset=data, pack="cal", n=n, cap_x=x, speed_x=1.0,
                            capacity=cap, delta=delta, data_sha256=rule["input_hashes"][data])
                ref = dict(ours_us=controls[data, n, x, "Ours"], mdd_us=controls[data, n, x, "MDD-Base"],
                           external="", best_us="", old_plan_ms="")
                yield case, matrix.resolve(data), ref


def holdout(scope):
    tables = {p: overview.read(p) for p in PANELS}
    hashes = {r["dataset"]: r["data_sha256"] for r in overview.coverage(tables)}
    paths = {e.sha(p): p for p in overview.formal.HOLD.glob("*.json.gz")}
    cases = []
    for panel, table in tables.items():
        source = e.LAB / overview.PANELS[panel][0] / "runs.csv"
        seen = set()
        with source.open(encoding="utf8") as f:
            for r in csv.DictReader(f):
                if (r["method"] != "Ours" or r["turn"] != "0" or r["batch"] != "16"
                        or r.get("protocol", panel) != panel or r.get("stage", "closed") != "closed"):
                    continue
                data, pack, n, x, speed = r["dataset"], r["pack"], int(r["n"]), float(r["cap_x"]), float(r["speed_x"])
                key = (data, pack, n, x, speed)
                if key in seen:
                    raise ValueError(f"Duplicate {panel} {key}")
                seen.add(key)
                costs = table[key]
                winner = min(e.EXTERNAL, key=costs.__getitem__)
                sha = hashes[data]
                case = dict(panel=panel, dataset=data, pack=pack, n=n, cap_x=x, speed_x=speed,
                            capacity=int(r["capacity"]), delta=int(r["delta"]), data_sha256=sha)
                ref = dict(ours_us=costs["Ours"], mdd_us=costs["MDD-Base"], external=winner,
                           best_us=costs[winner], old_plan_ms=r.get("plan_cpu_ms", ""))
                cases.append((case, paths[sha], ref))
        if seen != table.keys():
            raise ValueError(f"Incomplete {panel}")
    losses = [t for t in cases if t[2]["ours_us"] > t[2]["best_us"]]
    with (overview.OUT / "losses.csv").open(encoding="utf8") as f:
        expected = {(r["panel"], r["dataset"], r["pack"], int(r["n"]), float(r["capacity_x"]),
                     float(r["speed_x"]), int(r["ours_us"]), int(r["best_us"])) for r in csv.DictReader(f)}
    actual = {(c["panel"], c["dataset"], c["pack"], c["n"], c["cap_x"], c["speed_x"],
               ref["ours_us"], ref["best_us"]) for c, _, ref in losses}
    if len(cases) != 665 or len(losses) != 22 or actual != expected:
        raise ValueError("Unexpected P1 grid or losses")
    if scope == "largest":
        return [max(losses, key=lambda t: t[2]["ours_us"] - t[2]["best_us"])]
    if scope == "matched":
        return [t for t in cases if t[0]["panel"] in ("P1c", "P1d")]
    return losses if scope == "losses" else cases


def sources():
    extra = [e.methods.ARCHIVE / "closed_loop.py"]
    return e.sources("Ours") | {e.relative(p): e.sha(p) for p in extra} | {"worker": e.digest(inspect.getsource(run))}


def run(task):
    from closed_loop import simulate

    spec, path, _ = task
    c = spec["case"]
    if spec["sources"] != sources():
        raise ValueError("Source changed during replay")
    seq = e.dataset(path, c["data_sha256"])[1][c["pack"]][:c["n"]]
    out = simulate(seq, c["capacity"], c["delta"], "Ours", profile="paired", mode="soft",
                   batch=16, refresh_on_return=True, **spec["options"])
    if (out["recoveries"] != 6 * c["n"] or out["peak_pages"] > c["capacity"]
            or out["J_us"] < 0 or out["sum_jct_us"] != out["J_us"] + sum(t.gap + t.use for s in seq for t in s)):
        raise ValueError(f"Invalid six-turn execution: {c}")
    return {k: v for k, v in out.items() if k != "events"}


def summarize(rows):
    for method in sorted({r["method"] for r in rows}):
        batch = [r for r in rows if r["method"] == method]
        for axis, groups in (("all", ["ALL"]), ("panel", PANELS), ("dataset", sorted({r["dataset"] for r in batch}))):
            for group in groups:
                part = [r for r in batch if axis == "all" or r[axis] == group]
                if not part:
                    continue
                for control in ("ours_us", "mdd_us", "best_us"):
                    if part[0][control] == "":
                        continue
                    diffs = [r["J_us"] - r[control] for r in part]
                    base = sum(r[control] for r in part)
                    new = sum(r["J_us"] for r in part)
                    yield dict(method=method, axis=axis, group=group, control=control, cases=len(part),
                               wins=sum(d < 0 for d in diffs), ties=diffs.count(0), losses=sum(d > 0 for d in diffs),
                               J_us=new, control_us=base, reduction_pct=round((base-new)*100/base, 6) if base else "",
                               worst_extra_us=max(0, max(diffs)), gross_extra_us=sum(max(0, d) for d in diffs),
                               plan_cpu_ms=round(sum(r["plan_cpu_ms"] for r in part), 4),
                               replans=sum(r["replans"] for r in part),
                               replay_wall_ms=round(sum(r["replay_wall_ms"] for r in part), 4))


def evaluate(scope, names, jobs, dry=False, *, worker=run, source_fn=sources, variants=VARIANTS):
    cases = list(calibration()) if scope == "cal" else holdout(scope)
    code = source_fn()
    tasks, references = {}, {}
    for case, path, ref in cases:
        for name in names:
            spec = dict(case=case, method=name, execution=dict(turn=0), options=variants[name], sources=code)
            key = e.digest(spec)
            tasks[key] = spec, path, None
            references[key] = ref
    if len(tasks) != len(cases) * len(names):
        raise ValueError("Duplicate work")
    results = matrix.evaluate(tasks, HERE / "cache", jobs, dry, worker=worker)
    if dry:
        return
    rows = []
    for key, (spec, _, _) in tasks.items():
        ref = references[key]
        metrics = results[key][1]
        if spec["method"] == "PlanProtected" and metrics["J_us"] != ref["ours_us"]:
            raise ValueError(f"Historical Ours mismatch: {spec['case']}")
        rows.append(dict(**spec["case"], method=spec["method"], **spec["options"], **ref, **metrics,
                         extra_ours_us=metrics["J_us"] - ref["ours_us"],
                         extra_best_us=metrics["J_us"] - ref["best_us"] if scope != "cal" else "", record=key))
    summary = list(summarize(rows))
    protocol = dict(scope=scope, variants={k: variants[k] for k in names}, sources=code,
                    references=e.digest(references), records=list(tasks))
    folder = HERE / "results" / (scope + "-" + e.digest(protocol)[:12])
    folder.mkdir(parents=True, exist_ok=True)
    files = {"runs.csv": rows, "summary.csv": summary,
             "regressions.csv": [r for r in rows if r["extra_ours_us"] > 0 or (scope != "cal" and r["extra_best_us"] > 0)]}
    for filename, data in files.items():
        bench.write_csv(folder / filename, data)
    matrix.dump(folder / "manifest.json", dict(**protocol, files={f: e.sha(folder / f) for f in files}))
    print(folder, flush=True)
    for r in summary:
        if r["axis"] == "all" and r["control"] != "mdd_us":
            print(r["method"], r["control"], r["wins"], r["ties"], r["losses"], r["J_us"], r["reduction_pct"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("cal", "largest", "losses", "matched", "all"))
    parser.add_argument("--variants", choices=VARIANTS, nargs="+", default=["Feedback"])
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    evaluate(args.scope, args.variants, args.jobs, args.dry_run)
