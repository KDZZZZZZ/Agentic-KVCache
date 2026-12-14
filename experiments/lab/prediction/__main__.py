"""P1e. Six-turn perturbation sweep with paired, immutable P1d controls."""
import argparse
import csv
import io
from pathlib import Path

import engine as e
import formal
import matrix
from . import external, replay
from .report import summarize

MAIN = (*e.cpu.PRIMARY, "MDD-Exact")
NO_HOLD = frozenset(e.cpu.PRIMARY) - {"Ours"}
SEEDS = (17, 43, 89)
# Integer percentages of the original duration. Seed 0 means signed bias.
SCENARIOS = {
    "clean": (0, 0, (0,)),
    **{f"return-{p}": (p, 0, SEEDS) for p in (10, 25, 50, 100)},
    "early-50": (-50, 0, (0,)),
    "late-50": (50, 0, (0,)),
    "hold-50": (0, 50, SEEDS),
    "joint-50": (50, 50, SEEDS),
}
CONTROL = e.LAB / "results/formal-p1d/804bd6a46927/runs.csv"
CONTROL_SHA = "b8ab4af745aa6c48ca8411e405871860d68e6fb67a94b64049d59d4547e07ae8"


def controls():
    if e.sha(CONTROL) != CONTROL_SHA:
        raise ValueError("P1d control table changed")
    with CONTROL.open(encoding="utf8", newline="") as f:
        return {r["record"]: {k: float(r[k]) if k == "plan_cpu_ms" else int(r[k]) for k in e.METRICS}
                for r in csv.DictReader(f)}


def expand(extra, scenarios):
    formal.check_selection()
    original, _ = formal.grid("p1d", additions=extra)
    code = {p.name: e.sha(p) for p in (Path(replay.__file__), replay.PATCH)}
    jobs, entries = {}, []
    for clean, (spec, path, plugin) in original.items():
        c, name = spec["case"], spec["method"]
        if (name not in MAIN and name not in extra) or c["cap_x"] not in (.75, 1.) or c["speed_x"] != 1:
            continue
        for scenario in scenarios:
            gap, hold, seeds = SCENARIOS[scenario]
            for seed in seeds:
                # Retain A. The nine external policies do not consume the hold estimate.
                g = 0 if name == "A" else gap
                h = 0 if name in NO_HOLD else hold
                record, trial = clean, spec
                if g or h:
                    times = replay.predictions(path, c["data_sha256"], c["pack"], c["n"], g, h, seed)
                    noise = dict(gap_pct=g, hold_pct=h, seed=seed, forecast_sha256=e.digest(times), code=code)
                    if name in ("MIA-style", "Continuum"):
                        noise["adapter"] = e.sha(Path(external.__file__))
                    trial = dict(spec, prediction=noise)
                    record = e.digest(trial)
                jobs[record] = trial, path, plugin
                entries.append(dict(condition=e.digest(c), method=name, **c, scenario=scenario, seed=seed,
                                    gap_pct=gap, hold_pct=hold, clean=clean, record=record))
    return jobs, entries


def publish(tasks, entries, scores):
    records = []
    for entry in entries:
        record = entry["record"]
        origin, values = scores[record]
        records.append(dict(**entry, origin=origin, **values))
    records.sort(key=lambda r: (r["scenario"], r["seed"], r["condition"], r["method"]))
    summary = summarize(records)
    lock = dict(protocol="P1e", control=CONTROL_SHA, inputs=sorted({r["data_sha256"] for r in records}),
                scenarios={k: v for k, v in SCENARIOS.items() if k in {r["scenario"] for r in records}},
                code={p.name: e.sha(p) for p in (*replay.HERE.glob("*.py"), replay.PATCH)
                      if not p.name.startswith("test_")},
                methods={v[0]["method"]: v[0]["sources"] for v in tasks.values()},
                predictions={k: s["prediction"]["forecast_sha256"] for k, (s, _, _) in tasks.items()
                             if "prediction" in s}, records=sorted(tasks))
    out = replay.HERE / "results" / e.digest(lock)[:12]
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in (("runs.csv", records), ("summary.csv", summary)):
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        path = out / name
        if path.exists():
            if path.read_bytes() != buf.getvalue().encode():
                raise ValueError(f"changed report: {path}")
        else:
            path.write_bytes(buf.getvalue().encode())
    lock["files"] = {n: e.sha(out / n) for n in ("runs.csv", "summary.csv")}
    manifest = out / "manifest.json"
    if manifest.exists():
        if e.digest(matrix.read(manifest)) != e.digest(lock):
            raise ValueError("changed reporting manifest")
    else:
        matrix.dump(manifest, lock)
    print(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--add", nargs="+", default=[])
    p.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS), default=list(SCENARIOS))
    args = p.parse_args()
    if args.jobs < 1 or any(Path(k).name != k or k in MAIN for k in args.add):
        p.error("expected positive worker count and distinct additional planners")
    scenarios = list(dict.fromkeys(["clean", *args.scenarios]))
    jobs, entries = expand(formal.plans(args.add), scenarios)
    old = controls()
    scores = {k: ("P1d", old[k]) for k in jobs if k in old}
    main_clean = {r["clean"] for r in entries if r["method"] in MAIN}
    if len(main_clean) != 18 * len(MAIN) or not main_clean <= scores.keys():
        raise ValueError("missing original P1d controls")
    remaining = {k: task for k, task in jobs.items() if k not in scores}
    print(f"P1e paired rows={len(entries)}, unique={len(jobs)}, P1d={len(scores)}", flush=True)
    scores.update(matrix.evaluate(remaining, e.LAB / "cache", args.jobs, args.dry_run, worker=external.run))
    if not args.dry_run:
        publish(jobs, entries, scores)


if __name__ == "__main__":
    main()
