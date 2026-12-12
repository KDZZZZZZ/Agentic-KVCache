"""P1a/P1b archived equivalence and transfer to independent six-turn test groups."""

import argparse
import contextlib
import inspect
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from itertools import product
from pathlib import Path
from unittest.mock import patch

import bench
import engine as e
import matrix
from audit_versions import ARCHIVE, RESULTS, original_inputs, rows
from e2 import one_snapshot

HERE = e.LAB / "transfer"
HOLDOUT = e.LAB / "datasets/holdout"
DATA = ("copilot", "freeinference", "tracelab")
GROUPS = ("test1", "test2", "test3")
CONTROLS = ("A", "B", "D", "E")
nullcontext: Callable[[], contextlib.AbstractContextManager] = contextlib.nullcontext


def grid(label, base, ref):
    """N=12 anchors every capacity in both protocols, independent of the test set."""
    for p, n, cap_x, speed in (
        *product(("P1a",), (12,), (0.55, 0.9, 1.25), (5.0, 1.0, 0.5)),
        *product(("P1b",), (8, 12, 16, 20), (629 / 1030, 1.0, 1431 / 1030), (2.0, 1.0, 0.5)),
    ):
        yield dict(
            dataset=label,
            protocol=p,
            n=n,
            cap_x=cap_x,
            speed_x=speed,
            capacity=max(1, round(ref * cap_x)),
            delta=max(1, round(base / speed)),
        )


def stages(case, seq):
    if len(seq) != case["n"] or any(len(s) != 6 for s in seq):
        raise ValueError("Expected N distinct six-turn sessions")
    turns = range(7) if case["protocol"] == "P1b" else (0,)
    for turn in turns:
        need = max(t.pages for s in seq for t in ([s[turn - 1]] if turn else s))
        yield turn, need <= case["capacity"]


def replay(seq, case, turn, method, batch, profile, plugin_path=None):
    capacity = case["capacity"]
    hot = None
    if turn:
        seq, _, hot = one_snapshot(seq, turn - 1, capacity)
    dispatch = method
    binding = nullcontext()
    if plugin_path or method not in (*e.cpu.POLICIES, "B", "D"):
        dispatch = "Ours"
        if plugin_path:
            custom = e.plugin(plugin_path, e.sha(plugin_path))

            def choose(_name, jobs, cap, delta):
                return custom.decide(tuple(jobs), cap, delta)
        else:

            def choose(_name, jobs, cap, delta):
                return e.methods.decide(method, jobs, cap, delta)

        binding = patch.object(e.simulator, "decide", choose)
    with binding:
        out = e.simulator.simulate(
            seq,
            capacity,
            case["delta"],
            dispatch,
            batch=batch,
            mode="soft",
            profile=profile,
            initial=hot,
        )
    if out["recoveries"] != len(seq) * (1 if turn else 6) or out["peak_pages"] > capacity:
        raise AssertionError("Incomplete replay or capacity violation")
    return {
        k: out[k] for k in ("J_us", "recoveries", "read_pages", "replans", "makespan_us", "sum_jct_us")
    }


def verify_case(task):
    label, pack, seq, cap, d, expected, expected_snapshots, batch = task
    protocol = "P1a" if label == "FreeInference" else "P1b"
    case = dict(dataset=label, protocol=protocol, pack=pack, n=len(seq), capacity=cap, delta=d)
    result = []
    for turn, want in enumerate([expected, *expected_snapshots]):
        got = replay(seq, case, turn, "E", batch, "archive")
        if got["J_us"] != want:
            raise AssertionError((case, turn, batch, want, got))
        result.append(dict(**case, turn=turn, batch=batch, method="E", expected_J_us=want, **got))
    return result


def archived(workers):
    """Reconstruct historical E inputs and compare every saved absolute setting."""
    source_files = [
        ARCHIVE / "frozen/turns.csv",
        ARCHIVE / "e2.py",
        e.LAB / "audit_versions.py",
        *(
            RESULTS / f
            for f in (
                "freeinference_source.json",
                "freeinference_sessions.csv",
                "freeinference_paper.csv",
                "freeinference.csv",
                *(f"paper_{p}.csv" for p in GROUPS),
            )
        ),
    ]
    sources = e.sources("E") | {e.relative(f): e.sha(f) for f in source_files}
    signature = e.digest(
        [sources, inspect.getsource(verify_case), inspect.getsource(replay), inspect.getsource(archived)]
    )
    output = HERE / "archive" / signature[:12]
    if (output / "manifest.json").exists():
        verify_report(output, signature)
        print("Reused archive", output, flush=True)
        return
    lm = {
        (p, int(r["concurrency"]), int(r["capacity"]), int(r["page_us"]), int(r["turn"])): int(r["J_us"])
        for p in GROUPS
        for r in rows(f"paper_{p}.csv")
        if r["stage"] == "snapshot" and r["policy"] == "E"
    }
    fi = {
        (r["pack"], int(r["capacity_blocks"]), int(r["block_us"])): int(r["J_us"])
        for r in rows("freeinference.csv")
        if r["policy"] == "E"
    }
    expected_lm = set(product(GROUPS, (8, 12, 16, 20), (629, 1030, 1431), (516, 1032, 2064), range(6)))
    expected_fi = set(product(("1", "2", "3"), (11649, 19062, 26475), (100, 500, 1000)))
    if set(lm) != expected_lm or set(fi) != expected_fi:
        raise ValueError("Historical grid changed")
    tasks: list[tuple] = []
    for label, p, seq, c, d, value in original_inputs():
        if label == "FreeInference":
            tasks.append((label, p, seq, c, d, fi.pop((p, c, d)), [], 1))
            snapshots = []
        else:
            snapshots = [lm.pop((p, len(seq), c, d, i)) for i in range(6)]
        tasks.append((label, p, seq, c, d, value, snapshots, 16))
    if fi or lm or len(tasks) != 162:
        raise ValueError("Archive coverage mismatch")
    tasks.sort(key=lambda task: task[-1])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = [row for block in pool.map(verify_case, tasks) for row in block]
    output.mkdir(parents=True, exist_ok=True)
    bench.write_csv(output / "runs.csv", records)
    matrix.dump(
        output / "manifest.json",
        dict(
            id=signature,
            rows=len(records),
            profile="archive-soft",
            sources=sources,
            files={"runs.csv": e.sha(output / "runs.csv")},
        ),
    )
    print("Archive checked", len(records), output, flush=True)


def verify_report(folder, signature):
    meta = matrix.read(folder / "manifest.json")
    if meta["id"] != signature or any(e.sha(folder / k) != v for k, v in meta["files"].items()):
        raise ValueError(f"Report changed: {folder}")


@lru_cache(maxsize=128)
def sources(name, plugin):
    return e.sources({"B": "A", "D": "EDD-Exact"}.get(name, name), plugin) | {
        e.relative(ARCHIVE / "e2.py"): e.sha(ARCHIVE / "e2.py")
    }


def run(task):
    spec, path, plugin = task
    case = spec["case"]
    name = spec["method"]
    if e.digest(sources(name, plugin)) != spec["code"]:
        raise ValueError(f"Method source changed before worker startup: {name}")
    _, packs = e.dataset(path, spec["data"])
    seq = packs[case["pack"]][: case["n"]]
    return [
        dict(turn=t, **replay(seq, case, t, name, spec["batch"], "paired", plugin))
        for t in spec["turns"]
    ]


def prepare(paths, methods):
    tasks, skips = {}, []
    drivers: tuple[Callable, ...] = (grid, stages, replay, run)
    driver = e.digest([inspect.getsource(f) for f in drivers])
    for path in paths:
        digest = e.sha(path)
        doc, packs = e.dataset(path, digest)
        ref = e.cpu.calibrated_capacity(packs["cal"], 12)
        if not ref:
            raise ValueError(f"{path}: insufficient calibration")
        for pack in GROUPS:
            for cell in grid(doc["dataset"], doc["baseline_page_us"], ref):
                case = dict(**cell, pack=pack)
                available = list(stages(case, packs[pack][: cell["n"]]))
                turns = [t for t, ok in available if ok]
                batches = [(16, methods)]
                if cell["protocol"] == "P1a":
                    batches.append((1, dict.fromkeys(CONTROLS)))
                for batch, plans in batches:
                    for t, ok in available:
                        if not ok:
                            skips.append(
                                dict(**case, turn=t, batch=batch, reason="request exceeds capacity")
                            )
                    if not turns:
                        continue
                    for name, plugin in plans.items():
                        spec = dict(
                            data=digest,
                            case=case,
                            method=name,
                            batch=batch,
                            turns=turns,
                            profile="paired-soft",
                            driver=driver,
                            code=e.digest(sources(name, plugin)),
                        )
                        tasks[e.digest(spec)] = (spec, path, plugin)
    return tasks, skips


def evaluate(tasks, workers, cache, dry):
    results = {}
    missing = []
    for key, task in tasks.items():
        path = cache / f"{key}.json"
        if path.exists():
            results[key] = matrix.cached(path, key)
        else:
            missing.append(key)
    print("method-grid jobs", len(tasks), "cached", len(results), "missing", len(missing), flush=True)
    if dry or not missing:
        return results
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(run, tasks[key]): key for key in missing}
        for i, job in enumerate(as_completed(jobs), 1):
            key = jobs[job]
            metrics = job.result()
            matrix.dump(
                cache / f"{key}.json",
                dict(spec=tasks[key][0], metrics=metrics, checksum=e.digest([key, metrics])),
            )
            results[key] = metrics
            if i % 200 == 0 or i == len(missing):
                print(f"{i}/{len(missing)}", flush=True)
    return results


def report(tasks, skips, results, lock):
    reporting = e.digest([inspect.getsource(report), inspect.getsource(bench.pairs)])
    signature = e.digest([list(tasks), skips, lock, reporting])
    output = HERE / "results" / signature[:12]
    if (output / "manifest.json").exists():
        verify_report(output, signature)
        return output
    grouped: dict[tuple, list] = defaultdict(list)
    inputs, code = {}, {}
    for key, (spec, path, plugin) in tasks.items():
        name, batch = spec["method"], spec["batch"]
        case = spec["case"]
        dispatch = name if name in CONTROLS else ("Ours" if plugin else e.methods.policy(name))
        if [m["turn"] for m in results[key]] != spec["turns"]:
            raise ValueError(f"Incomplete block: {key}")
        inputs[e.relative(path)] = spec["data"]
        code[name] = sources(name, plugin)
        for metrics in results[key]:
            turn = metrics["turn"]
            stage = "immediate" if turn else "closed"
            condition = e.digest([spec["data"], case, batch, turn])
            grouped[case["protocol"], stage, batch].append(
                dict(
                    **case,
                    stage=stage,
                    batch=batch,
                    method=name,
                    dispatch=dispatch,
                    refresh_on_return=dispatch == "Ours",
                    respect_order=dispatch == "Ours",
                    **metrics,
                    condition=condition,
                    record=key,
                )
            )
    records = []
    summary: list[dict] = []
    for (protocol, stage, batch), block in sorted(grouped.items()):
        records.extend(block)
        summary.extend(
            dict(protocol=protocol, stage=stage, batch=batch, **row)
            for row in bench.pairs(block, "J_us")
        )
    if not records:
        raise ValueError("No feasible cases")
    output.mkdir(parents=True, exist_ok=True)
    files = {"runs.csv": records, "summary.csv": summary, "skipped.csv": skips}
    for file, table in files.items():
        bench.write_csv(output / file, table)
    matrix.dump(
        output / "manifest.json",
        dict(
            id=signature,
            selection=lock,
            reporting=reporting,
            profile="paired-soft native",
            rows=len(records),
            driver=next(iter(tasks.values()))[0]["driver"],
            stages={
                "closed": "six recorded hold durations",
                "immediate": "one independently warmed turn, estimated hold as in e2.one_snapshot",
            },
            skips=len(skips),
            inputs=inputs,
            sources=code,
            files={f: e.sha(output / f) for f in files},
        ),
    )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="store_true", help="Only check original E results")
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, 5))
    parser.add_argument("--data", nargs="+", choices=DATA, default=DATA)
    parser.add_argument("--add", nargs="+", choices=e.methods.NAMES, default=[])
    parser.add_argument("--plugin", action="append", type=Path, default=[])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.archive:
        if args.dry_run:
            parser.error("--archive runs the historical E check, omit --dry-run")
        archived(args.jobs)
        return
    lock = e.LAB / "selection/lock.json"
    selection = matrix.read(lock)
    for filename, digest in selection["checksums"].items():
        if e.sha(lock.parent / filename) != digest:
            raise ValueError(f"Selection lock mismatch: {filename}")
    plans = {name: None for name in (*e.cpu.POLICIES, selection["main"], *args.add)}
    for path in args.plugin:
        if path.stem in (*e.methods.NAMES, *CONTROLS) or path.stem in plans:
            raise ValueError(f"Reserved or repeated name: {path.stem}")
        plans[path.stem] = path.resolve(strict=True)
    paths = [HOLDOUT / f"{d}.json.gz" for d in dict.fromkeys(args.data)]
    for path in paths:
        if matrix.read(path.with_suffix("").with_suffix(".manifest.json"))["file_sha256"] != e.sha(path):
            raise ValueError(f"Holdout checksum mismatch: {path}")
    tasks, skips = prepare(paths, plans)
    print(
        "expected rows",
        sum(len(s["turns"]) for s, _, _ in tasks.values()),
        "skipped conditions",
        len(skips),
        flush=True,
    )
    results = evaluate(tasks, args.jobs, HERE / "cache", args.dry_run)
    if not args.dry_run:
        print(report(tasks, skips, results, e.sha(lock)))


if __name__ == "__main__":
    main()
