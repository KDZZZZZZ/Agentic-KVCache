"""Reconcile formal Ours decisions with the saved, uninstrumented runs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import bench
import engine as e
import formal
import matrix


def observe(task):
    spec, path, ext = task
    marker = dict(record=e.digest(spec), script=e.sha(Path(__file__)))
    key = e.digest(marker)
    output = e.LAB / "decisions" / "cache" / f"{key}.json"
    previous = matrix.cached(e.LAB / "cache" / f"{marker['record']}.json", marker["record"])
    if output.exists():
        metrics = matrix.cached(output, key)
    else:
        base = e.simulator.decide
        metrics = dict(
            plans=0,
            multi_job=0,
            multi_missing=0,
            partial_keep=0,
            locked_pages=0,
            total_jobs=0,
            total_missing=0,
            more_than_one_hot_page=0,
            max_missing=0,
        )

        def count(policy, jobs, capacity, delta):
            plan = base(policy, jobs, capacity, delta)
            missing = sum(j[0] > j[1] for j in jobs)
            metrics["plans"] += 1
            metrics["total_jobs"] += len(jobs)
            metrics["total_missing"] += missing
            metrics["max_missing"] = max(metrics["max_missing"], missing)
            metrics["multi_job"] += len(jobs) > 1
            metrics["multi_missing"] += missing > 1
            metrics["partial_keep"] += any(0 < k < j[1] for k, j in zip(plan.keep, jobs))
            metrics["more_than_one_hot_page"] += sum(j[1] > 1 for j in jobs)
            metrics["locked_pages"] += sum(plan.keep)
            return plan

        with patch.object(e.simulator, "decide", count):
            replay = e.run(task)
        if any(replay[k] != v for k, v in previous.items() if k != "plan_cpu_ms"):
            raise ValueError(f"instrumentation changed output {marker}")
        metrics["J_us"] = replay["J_us"]
        matrix.dump(output, dict(spec=marker, metrics=metrics, checksum=e.digest([key, metrics])))
    if metrics["J_us"] != previous["J_us"] or metrics["plans"] != previous["replans"]:
        raise ValueError("Replay drift")
    return dict(**spec["case"], **metrics, **marker)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    formal.check_selection()
    tasks = [t for t in formal.grid("matched")[0].values() if t[0]["method"] == "Ours"]
    target = e.LAB / "decisions" / e.digest([e.sha(Path(__file__)), [t[0] for t in tasks]])[:12]
    target.mkdir(parents=True, exist_ok=True)
    hits = len(list((e.LAB / "decisions" / "cache").glob("*.json")))
    print(len(tasks), "conditions.", hits, "existing logs", flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(observe, sorted(tasks, key=lambda t: -t[0]["case"]["n"])))
    bench.write_csv(target / "runs.csv", rows)
    summary = []
    for src in sorted({row["dataset"] for row in rows}):
        for n in (8, 16, 32, 64, 128):
            data = [r for r in rows if r["dataset"] == src and r["n"] == n]
            counts = {
                k: sum(r[k] for r in data)
                for k in (
                    "plans",
                    "multi_job",
                    "multi_missing",
                    "partial_keep",
                    "total_jobs",
                    "total_missing",
                    "more_than_one_hot_page",
                )
            }
            summary.append(
                dict(
                    dataset=src,
                    n=n,
                    conditions=len(data),
                    **counts,
                    multi_missing_pct=round(100 * counts["multi_missing"] / counts["plans"], 4),
                )
            )
    bench.write_csv(target / "summary.csv", summary)
    matrix.dump(
        target / "manifest.json",
        dict(
            comparison="all deterministic stored metrics and replan count",
            script=e.sha(Path(__file__)),
            files={f: e.sha(target / f) for f in ("runs.csv", "summary.csv")},
        ),
    )
    print(target)


if __name__ == "__main__":
    main()
