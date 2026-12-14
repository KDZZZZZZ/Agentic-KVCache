"""P1 whole-request reads. All work and outputs are local to this protocol."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from functools import lru_cache, partial
from pathlib import Path
import sys
from unittest.mock import patch

import rf
from rf import LAB, e

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB / "closed_loop"))
sys.path.insert(0, str(HERE.parents[1] / "online-feedback"))
import replay as grid  # noqa: E402
import high_order  # noqa: E402
import fast_mia  # noqa: E402
import transfer  # noqa: E402
from prediction import external, replay as forecast  # noqa: E402
from prediction.__main__ import SCENARIOS  # noqa: E402

ONE = "Dynasearch-1T"
BASE = ("Ours", ONE, *e.EXTERNAL)
COUNTS = (
    "missing",
    "competing",
    "frontier",
    "frontier_competing",
    "over_B",
    "reserve_only",
    "capacity_fallback",
    "sum_B",
)
METRICS = (*e.METRICS, "peak_pages", "capacity_refusals", "p95_us", "p99_us")


@lru_cache
def plugin(name):
    path = LAB / "planners" / (name + ".py")
    return e.plugin(path, e.sha(path)).decide


def audit_reads(out, seq, hot, capacity):
    """An accepted read must cover the physical deficit immediately before issue."""
    hot = list(hot)
    starts = partial_reads = total = 0
    for x in out["events"]:
        i = x["i"]
        if x["event"] == "evict":
            hot[i] -= x["pages"]
        elif x["event"] == "tool_wait":
            hot[i] = x["resident"]
        elif x["event"] == "read_complete":
            hot[i] += x["pages"]
        elif x["event"] == "read_start":
            need = seq[i][x["turn"]].pages - hot[i]
            if not 0 < x["pages"] <= need:
                raise ValueError("invalid read")
            starts += 1
            total += x["pages"]
            partial_reads += x["pages"] != need
    if (
        total != out["read_pages"]
        or out["peak_pages"] > capacity
        or out["recoveries"] != sum(map(len, seq))
        or out["sum_jct_us"] != out["J_us"] + sum(t.gap + t.use for s in seq for t in s)
    ):
        raise ValueError("inconsistent replay")
    return starts, partial_reads


def measure(seq, case, method, hot=None, times=None):
    sim = forecast.simulator() if times is not None else e.simulator
    counts: Counter[str] = Counter()
    native = method if method in e.EXTERNAL else "Ours"
    cap = case["capacity"]
    initial = sim.warm([s[0].pages for s in seq], cap) if hot is None else hot
    with ExitStack() as stack:
        if method not in e.EXTERNAL:
            if method == ONE:
                choose = plugin(ONE)
                import kv_order_search

                kv_order_search._kernel()
            else:
                high_order.kernel()
                stack.enter_context(
                    patch.object(rf.rank.lazy_prefix, "choose_order", high_order.order)
                )
                if method == "Ours":
                    choose = plugin("Lazy-Prefix")
                else:
                    value = method.removeprefix("RF@")
                    b = None if value == "auto" else int(value)
                    choose = partial(rf.decide, batch=b, counts=counts)
            stack.enter_context(
                patch.object(
                    sim, "decide", lambda _, jobs, m, d: choose(tuple(jobs), m, d)
                )
            )
        elif method == "Continuum" and times is not None:
            stack.enter_context(patch.object(sim, "PaperState", external.DemandOnly))
        elif method == "MIA-style":
            stack.enter_context(
                patch.object(fast_mia.paper.PaperState, "mia", fast_mia.quick)
            )
        kwargs = {"forecasts": times} if times is not None else {}
        out = sim.simulate(
            seq,
            cap,
            case["delta"],
            native,
            batch=0,
            mode="soft",
            profile="paired",
            initial=initial,
            actions=True,
            **kwargs,
        )
    starts, small = audit_reads(out, seq, initial, cap)
    # TokenCake's own half-prefetch rule is independent of the executor cap.
    if small and method != "TokenCake":
        raise ValueError(("unexpected partial reads", case, method, small))
    if counts["missing"] != sum(
        counts[k] for k in ("frontier", "over_B", "reserve_only", "capacity_fallback")
    ):
        raise ValueError("unclassified RF decisions")
    return dict(
        method=method,
        **{k: out[k] for k in METRICS},
        starts=starts,
        partial_reads=small,
        **{k: counts[k] for k in COUNTS},
    )


def trials(task):
    case, path, section, methods, version = task
    cache = HERE / "cache" / version / (e.digest([case, section]) + ".json")
    if cache.exists():
        data = grid.matrix.read(cache)
        if e.digest(data["rows"]) != data["sha"] or data["case"] != case:
            raise ValueError("changed cached measurement")
        return data["rows"]
    _, packs = e.dataset(path, case["data_sha256"])
    seq = packs[case["pack"]][: case["n"]]
    result = []
    if section == "P1b-immediate":
        for turn in range(6):
            snapshot, _, hot = transfer.one_snapshot(seq, turn, case["capacity"])
            for method in methods:
                result.append(
                    dict(
                        **case,
                        section=section,
                        turn=turn + 1,
                        scenario="original",
                        seed=0,
                        **measure(snapshot, case, method, hot),
                    )
                )
    else:
        # For P1e, reuse the original row and every identical forecast within a case.
        observed = {}
        settings = {"original": (0, 0, (0,))}
        if section == "P1e":
            base = grid.matrix.read(cache.with_name(e.digest([case, "P1d"]) + ".json"))
            if base["case"] != case or base["sha"] != e.digest(base["rows"]):
                raise ValueError("changed P1d reference")
            observed = {
                (row["method"], 0, 0, 0): {
                    k: row[k]
                    for k in ("method", *METRICS, "starts", "partial_reads", *COUNTS)
                }
                for row in base["rows"]
            }
            settings = SCENARIOS
        for scenario, (gap, hold, seeds) in settings.items():
            for seed in seeds:
                for method in methods:
                    g = 0 if method == "A" else gap
                    h = 0 if method in e.EXTERNAL else hold
                    key = (method, g, h, seed if g or h else 0)
                    if key not in observed:
                        times = (
                            forecast.predictions(
                                path,
                                case["data_sha256"],
                                case["pack"],
                                case["n"],
                                g,
                                h,
                                seed,
                            )
                            if g or h
                            else None
                        )
                        observed[key] = measure(seq, case, method, times=times)
                    result.append(
                        dict(
                            **case,
                            section=section if scenario == "original" else "P1e",
                            turn=0,
                            scenario=scenario,
                            seed=seed,
                            **observed[key],
                        )
                    )
    grid.matrix.dump(cache, dict(case=case, rows=result, sha=e.digest(result)))
    return result


def sources():
    files = [
        Path(__file__),
        Path(rf.__file__),
        Path(high_order.__file__),
        Path(high_order.__file__).with_suffix(".cpp"),
        Path(forecast.__file__),
        forecast.PATCH,
        Path(external.__file__),
        Path(fast_mia.__file__),
        Path(grid.__file__),
        Path(transfer.__file__),
        LAB / "prediction/__main__.py",
        e.methods.ARCHIVE / "e2.py",
    ]
    hashes = {e.relative(p): e.sha(p) for p in files}
    for name in ("Rank-Frontier", ONE, "Lazy-Prefix"):
        hashes.update(e.sources(name, LAB / "planners" / (name + ".py")))
    return hashes


def main(args):
    if args.jobs < 1 or len(set(args.rf_batch)) != len(args.rf_batch):
        raise ValueError("positive worker count and distinct RF batch sizes required")
    for b in args.rf_batch:
        if b != "auto" and (not b.isdecimal() or int(b) <= 0 or str(int(b)) != b):
            raise ValueError("use auto or positive integer page counts")
    grid.select_main.verify_lock()
    grid.matrix.verify()
    methods = tuple("RF@" + b for b in args.rf_batch) + BASE
    spec = dict(
        protocol="P1-whole-v1",
        batch=0,
        rf_batch=args.rf_batch,
        methods=methods,
        sources=sources(),
    )
    version = e.digest(spec)[:16]
    folder = HERE / "results" / version
    print("version", version, "methods", methods, flush=True)
    tasks = []
    noise = []
    for case, path, _ in grid.holdout("all"):
        panel = case["panel"]
        tasks.append((case, path, panel, methods, version))
        if panel == "P1d" and case["cap_x"] in (0.75, 1.0) and case["speed_x"] == 1.0:
            noise.append((case, path, "P1e", methods, version))
        if panel == "P1b":
            tasks.append((case, path, "P1b-immediate", methods, version))
    tasks.sort(
        key=lambda t: (t[2] != "P1d", t[0]["cap_x"] not in (0.75, 1.0), -t[0]["n"])
    )
    by_panel: dict[str, list[dict]] = {
        k: [] for k in (*grid.PANELS, "P1b-immediate", "P1e")
    }
    with ProcessPoolExecutor(args.jobs) as pool:
        collect(pool, tasks, by_panel)
        collect(pool, noise, by_panel)
    publish(folder, methods, spec, by_panel)


def collect(pool, tasks, by_panel):
    pending = {pool.submit(trials, t): t for t in tasks}
    for i, f in enumerate(as_completed(pending), 1):
        try:
            for row in f.result():
                by_panel[row["section"]].append(row)
        except Exception:
            print("failed", pending[f][0:3], flush=True)
            for request in pending:
                request.cancel()
            raise
        if i % (1 if len(tasks) < 20 else 25) == 0 or i == len(pending):
            print(i, "/", len(pending), flush=True)


def publish(folder, methods, spec, by_panel):
    if sources() != spec["sources"]:
        raise ValueError("source changed during run")
    folder.mkdir(exist_ok=True, parents=True)
    sizes = {
        "P1a": 81,
        "P1b": 324,
        "P1c": 197,
        "P1d": 63,
        "P1b-immediate": 1944,
        "P1e": 378,
    }
    files = {}
    for panel, rows in by_panel.items():
        if len(rows) != len(methods) * sizes[panel]:
            raise ValueError("missing rows")
        rows.sort(
            key=lambda r: tuple(
                r[k]
                for k in (
                    "scenario",
                    "seed",
                    "dataset",
                    "pack",
                    "n",
                    "cap_x",
                    "speed_x",
                    "turn",
                    "method",
                )
            )
        )
        file = folder / (panel + ".csv")
        grid.bench.write_csv(file, rows)
        files[file.name] = e.sha(file)
    grid.matrix.dump(
        folder / "manifest.json", dict(**spec, files=files, conditions=sizes)
    )
    print(folder, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--jobs", type=int, default=3)
    cli.add_argument("--rf-batch", nargs="+", default=["auto", "16", "4096"])
    main(cli.parse_args())
