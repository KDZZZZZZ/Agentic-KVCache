"""Count decision opportunities using the definitions in redesign/gpu/audit.py."""

import csv
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import engine as e
import matrix

OUT = e.LAB / "contention"
AUDIT = e.methods.CPU.parent / "gpu" / "results" / "audit.csv"
COUNTS = ("plans", "multi_job_plans", "multi_missing_plans", "partial_keep_plans")


def observe(task):
    original = e.simulator.decide
    counts = dict.fromkeys(COUNTS, 0)

    def instrument(policy, jobs, capacity, delta):
        decision = original(policy, jobs, capacity, delta)
        counts["plans"] += 1
        counts["multi_job_plans"] += len(jobs) > 1
        counts["multi_missing_plans"] += sum(n > hot for n, hot, *_ in jobs) > 1
        counts["partial_keep_plans"] += any(0 < k < job[1] for k, job in zip(decision.keep, jobs))
        return decision

    with patch.object(e.simulator, "decide", instrument):
        metrics = e.run(task)
    if counts["plans"] != metrics["replans"]:
        raise ValueError("Missing or double-counted decisions")
    return dict(**task[0]["case"], **counts, J_us=metrics["J_us"], key=e.digest(task[0]))


def totals(rows):
    return {k: sum(int(row[k]) for row in rows) for k in COUNTS}


def main():
    args = Namespace(
        data=["copilot", "tracelab_xl", "freeinference_xl"],
        n=[128, 12],
        capacity=[0.5, 1.0],
        speed=[1.0],
        batch=16,
        pack=None,
        turn=[0],
        legacy_grid=False,
        matched=False,
    )
    tasks, skipped = matrix.expand(args, {"Ours": None})
    if skipped or len(tasks) != 16:
        raise ValueError(f"Expected all 16 paired cases: {skipped}")
    manifest, summary = OUT / "manifest.json", OUT / "summary.csv"
    script = e.sha(Path(__file__))
    previous = {}
    if manifest.exists() and summary.exists():
        saved = matrix.read(manifest)
        if saved["script_sha256"] == script and saved["summary_sha256"] == e.sha(summary):
            with summary.open(encoding="utf8") as f:
                previous = {r["key"]: r for r in csv.DictReader(f)}
    missing = [task for key, task in tasks.items() if key not in previous]
    if missing:
        with ProcessPoolExecutor(max_workers=3) as pool:
            for row in pool.map(observe, missing):
                previous[row["key"]] = row
    rows = [previous[key] for key in tasks]
    checked = []
    for row in rows:
        key = row["key"]
        cache = e.LAB / "cache" / f"{key}.json"
        if cache.exists():
            reference = matrix.cached(cache, key)
            if (int(row["J_us"]), int(row["plans"])) != (reference["J_us"], reference["replans"]):
                raise ValueError(f"Native replay disagrees with diagnostic: {key}")
            checked.append(key)
    with AUDIT.open(encoding="utf8") as f:
        gpu = [r for r in csv.DictReader(f) if r["policy"] == "Ours" and r["phase"] == "formal"]
    if len(gpu) != 4:
        raise ValueError("Expected four original P3b Ours runs")
    OUT.mkdir(exist_ok=True)
    e.cpu.write_csv(summary, rows)
    replay = {str(n): totals([r for r in rows if int(r["n"]) == n]) for n in args.n}
    matrix.dump(
        manifest,
        dict(
            script_sha256=script,
            summary_sha256=e.sha(summary),
            inputs=vars(args),
            execution=next(iter(tasks.values()))[0]["execution"],
            sources=e.sources("Ours"),
            replay_by_n=replay,
            cache_matches=checked,
            historical_p3b=dict(
                audit=e.relative(AUDIT),
                sha256=e.sha(AUDIT),
                policy="Ours",
                runs=len(gpu),
                scope="Separate GPU controller and workload. Counts only.",
                **totals(gpu),
            ),
            definitions=dict(
                multi_job_plans="2+ pending jobs",
                multi_missing_plans="2+ jobs with pages > hot",
                partial_keep_plans="at least one 0 < keep < hot",
                J_us="total CPU replay wait",
            ),
        ),
    )
    print(f"Replay: {replay}. Cache checks: {len(checked)}. New: {len(missing)}. P3b: {totals(gpu)}")


if __name__ == "__main__":
    main()
