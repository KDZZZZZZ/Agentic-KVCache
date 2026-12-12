"""Compare planners in the frozen P1/P2 CPU executor, leaving published cells untouched."""

import argparse
import csv
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
CPU = HERE.parent / "redesign" / "cpu"
# Spawned workers can inherit a path with the archive's unrelated run.py first.
sys.path.insert(0, str(CPU))
import run as cpu  # noqa: E402
import simulator  # noqa: E402
from policies import Decision  # noqa: E402

DATASETS = {"lmcache": 34, "freeinference": 44, "tracelab": 44}
OPTIONS = dict(policy="Ours", batch=16, mode="soft", profile="paired")
TIMINGS = {"plan_cpu_ms", "plan_p95_us", "replay_wall_ms"}
FROZEN_CONTROLS = ("Ours", "Marginal", "MDD-Exact")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tasks(methods):
    """Read the exact frozen matrix, including exclusions, and verify its provenance."""
    sources = [CPU / p for p in ("run.py", "fixed_order.py", "scheduling_variants.py")]
    sources.append(HERE.parent / "prefix-study" / "prefix_solver.py")
    sources.extend(
        cpu.ARCHIVE / p for p in ("simulator.py", "policies.py", "paper_policies.py", "page.py")
    )
    source_hashes = {p.name: digest(p) for p in sources}
    provenance = {}
    cases: list[tuple] = []
    for name, number in DATASETS.items():
        root = CPU / "results" / name
        data = CPU.parent / "data" / (name + ".json.gz")
        recorded = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if (
            recorded["dataset_sha256"] != digest(data)
            or recorded["source_sha256"] != source_hashes
            or recorded["batch"] != OPTIONS["batch"]
        ):
            raise ValueError(f"{name} differs from frozen inputs, sources or batch")
        provenance[name] = dict(input_sha256=digest(data), runs_sha256=digest(root / "runs.csv"))
        doc, packs = cpu.load_dataset(data)
        frozen: dict[str, dict] = {}
        with (root / "runs.csv").open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["policy"] not in FROZEN_CONTROLS:
                    continue
                key = cpu.cell_key(
                    row["pack"],
                    int(row["concurrency"]),
                    float(row["capacity_multiple"]),
                    float(row["speed_multiple"]),
                )
                group = frozen.setdefault(key, {})
                if row["policy"] in group:
                    raise ValueError(f"Duplicate frozen condition {name}/{key}")
                group[row["policy"]] = row
        for key, group in frozen.items():
            if set(group) != set(FROZEN_CONTROLS):
                raise ValueError(f"Incomplete controls for {name}/{key}")
            row = group["Ours"]
            pack, n = row["pack"], int(row["concurrency"])
            multiple, speed = float(row["capacity_multiple"]), float(row["speed_multiple"])
            cap, delta = int(row["capacity_pages"]), int(row["page_us"])
            if (
                pack == "cal"
                or len(packs[pack]) < n
                or row["dataset"] != doc["dataset"]
                or cap != max(1, round(cpu.calibrated_capacity(packs["cal"], n) * multiple))
                or delta != max(1, round(doc["baseline_page_us"] / speed))
            ):
                raise ValueError(f"Unexpected frozen condition {name}/{key}")
            meta = dict(
                dataset=doc["dataset"],
                cell=key,
                pack=pack,
                concurrency=n,
                capacity_multiple=multiple,
                speed_multiple=speed,
                capacity_pages=cap,
                page_us=delta,
            )
            cases.append((len(cases), methods, meta, packs[pack][:n], group))
        if len(frozen) != number:
            raise ValueError(f"Expected {number} {name} cells, received {len(frozen)}")
    return cases, dict(frozen=provenance, frozen_source_sha256=source_hashes)


def replay(method, sessions, capacity, delta):
    # The executor switches LRU behavior on policy name. Keep that name constant
    # and swap only the planning function, isolated in this process for one run.
    if method is not None:
        from time_solver import solve_method

    decisions = []

    def decide(policy, jobs, cap, page_us):
        if method == "EDD-Exact":
            # D uses stable return order, exact retention, and no read delay.
            result = cpu.decide("D", jobs, cap, page_us)
        elif method is None or method in ("Marginal", "MDD-Exact"):
            result = cpu.decide(method or policy, jobs, cap, page_us)
        else:
            plan = solve_method(method, jobs, cap, page_us)
            result = Decision(plan.order, plan.keep, (0,) * len(jobs))
        decisions.append((result.order, result.keep))
        return result

    decide("Ours", [(1, 0, 0, 1)], 1, 1)
    decisions.clear()
    with patch.object(simulator, "decide", decide):
        out = simulator.simulate(sessions, capacity, delta, **OPTIONS)
    out.pop("events")
    if (
        out["replans"] != len(decisions)
        or out["peak_pages"] > capacity
        or out["recoveries"] != sum(map(len, sessions))
    ):
        raise AssertionError(f"{method} replay contract failed")
    # Hash the entire sequence of order and retention decisions outside the timer.
    fingerprint = hashlib.sha256(json.dumps(decisions, separators=(",", ":")).encode()).hexdigest()
    return out, fingerprint


def execute(task):
    index, methods, meta, sessions, frozen = task
    results = {}
    # Rotate the first method to distribute warm-cache effects.
    offset = index % len(methods)
    for method in methods[offset:] + methods[:offset]:
        out, fingerprint = replay(method, sessions, meta["capacity_pages"], meta["page_us"])
        name = method or "Ours"
        if name in frozen:
            for key, value in out.items():
                if key not in TIMINGS and value != type(value)(frozen[name][key]):
                    raise AssertionError((meta, key, value, frozen[name][key]))
        results[name] = dict(**meta, method=name, **out, decisions_sha256=fingerprint)
    control = results["Ours"]
    fixed_fields = control.keys() - TIMINGS - {"method"}
    for row in results.values():
        row.update(
            delta_J_us=row["J_us"] - control["J_us"],
            delta_reads=row["read_pages"] - control["read_pages"],
            same_decisions=row["decisions_sha256"] == control["decisions_sha256"],
        )
        if row["same_decisions"] and any(row[k] != control[k] for k in fixed_fields):
            raise AssertionError(f"Execution mismatch with identical decisions in {meta}")
    return [results[m or "Ours"] for m in methods]


def summarize(rows, methods):
    for dataset in dict.fromkeys(r["dataset"] for r in rows):
        groups = {m: [r for r in rows if r["dataset"] == dataset and r["method"] == m] for m in methods}
        baseline = sum(r["J_us"] for r in groups["Ours"])
        for method, group in groups.items():
            total = sum(r["J_us"] for r in group)
            differences = [r["delta_J_us"] for r in group]
            yield dict(
                dataset=dataset,
                method=method,
                conditions=len(group),
                wins=sum(x < 0 for x in differences),
                ties=differences.count(0),
                losses=sum(x > 0 for x in differences),
                decisions_changed=sum(not r["same_decisions"] for r in group),
                sum_J_us=total,
                delta_J_us=total - baseline,
                reduction_fraction=(baseline - total) / baseline if baseline else "",
                read_pages=sum(r["read_pages"] for r in group),
                replans=sum(r["replans"] for r in group),
                sum_plan_cpu_ms=round(sum(r["plan_cpu_ms"] for r in group), 6),
                sum_replay_wall_ms=round(sum(r["replay_wall_ms"] for r in group), 6),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--check-baseline", action="store_true", help="Verify original runs without writing files"
    )
    args = parser.parse_args()
    methods: tuple[str | None, ...]
    if args.check_baseline:
        methods = (None,)
    else:
        from time_solver import METHODS

        methods = (*METHODS, "Marginal", "EDD-Exact", "MDD-Exact")
    jobs, manifest = tasks(methods)
    local = [HERE / "replay_trials.py", HERE / "time_solver.py"] if not args.check_baseline else []
    hashes = {p.name: digest(p) for p in local}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for group in pool.map(execute, jobs) for r in group]
    print(f"All {len(jobs)} original Ours cells reproduced. {len(rows)} total replays.")
    if args.check_baseline:
        return
    if hashes != {p.name: digest(p) for p in local}:
        raise RuntimeError("Experiment code changed during replay")
    manifest.update(
        source_sha256=hashes,
        methods=methods,
        cells=len(jobs),
        executor=OPTIONS,
        verified_methods=list(FROZEN_CONTROLS),
        workers=args.workers,
        python=sys.version.split()[0],
        verified_original_cells=len(jobs),
        timing="Parallel wall time. Planner time is separate from simulated J.",
        comparator="Ours. Positive reduction means lower cumulative J. Cells reuse sessions.",
    )
    destination = HERE / "results"
    destination.mkdir(exist_ok=True)
    cpu.write_csv(destination / "replay_cells.csv", rows)
    cpu.write_csv(destination / "replay_summary.csv", list(summarize(rows, methods)))
    cpu.write_json(destination / "replay_manifest.json", manifest)


if __name__ == "__main__":
    main()
