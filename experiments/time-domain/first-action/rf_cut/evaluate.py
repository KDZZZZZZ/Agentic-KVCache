"""Incremental RF-Cut replay. P1 whole-read controls are read-only."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "p1_whole"))
import whole as w  # noqa: E402
from whole import e, grid  # noqa: E402
import score as prior  # noqa: E402

NAME = "RF-Cut"
PLUGIN = w.LAB / "planners" / (NAME + ".py")
CONTROL = w.HERE / "reports/d1ecdcf483515487/results"
BRANCHES = ("original", "hold_guard", "slot_guard", "rolling")
CAL_METHODS = ("Ours", "Dynasearch-1T", "RF@auto", NAME)
FROZEN = "d4cd8d9312c5aca680688cabb83c1ddfd32c19e1dcf1ea7a0349d7cf93c18a7f"


@lru_cache
def candidate():
    return e.plugin(PLUGIN, FROZEN)


def measure(seq, c, initial=None, times=None):
    """Only pending jobs, projected capacity, page time and estimates enter RF-Cut."""
    sim = w.forecast.simulator() if times is not None else e.simulator
    select = candidate().choose
    w.high_order.kernel()
    counts: Counter[str] = Counter()

    def choose(_, jobs, m, d):
        result, branch = select(jobs, m, d)
        counts[branch] += 1
        if sum(n > r for n, r, _, _ in jobs) >= 2:
            counts["competing"] += 1
            counts["rolling_competing"] += branch == "rolling"
        return result

    cap = c["capacity"]
    hot = sim.warm([s[0].pages for s in seq], cap) if initial is None else initial
    opts = dict(forecasts=times) if times is not None else {}
    with (
        patch.object(w.rf.rank.lazy_prefix, "choose_order", w.high_order.order),
        patch.object(sim, "decide", choose),
    ):
        out = sim.simulate(
            seq,
            cap,
            c["delta"],
            "Ours",
            batch=0,
            mode="soft",
            profile="paired",
            initial=hot,
            actions=True,
            **opts,
        )
    issues, partial = w.audit_reads(out, seq, hot, cap)
    if partial or sum(counts[k] for k in BRANCHES) != out["replans"]:
        raise ValueError("incomplete action audit")
    return dict(
        method=NAME,
        **{k: out[k] for k in w.METRICS},
        starts=issues,
        partial_reads=partial,
        **{k: counts[k] for k in BRANCHES + ("competing", "rolling_competing")},
    )


def run_case(task):
    c, path, turn, scenario, seed = task
    _, packs = e.dataset(path, c["data_sha256"])
    seq = packs[c["pack"]][: c["n"]]
    hot = times = None
    if turn:
        seq, _, hot = w.transfer.one_snapshot(seq, turn - 1, c["capacity"])
    elif scenario != "original":
        gap, hold, _ = w.SCENARIOS[scenario]
        times = w.forecast.predictions(
            path, c["data_sha256"], c["pack"], c["n"], gap, hold, seed
        )
    return measure(seq, c, hot, times)


def calibrations():
    for c, _, _ in grid.calibration():
        yield c["dataset"], c["n"], c["cap_x"], 1, 0
    for name in grid.select_main.SOURCES:
        sizes = (128, 256) if name == "copilot" else (64,)
        for n in sizes:
            for off in (0, 256, 512, 768) if name == "copilot" else (0,):
                for x, speed in ((0.5, 1), (0.75, 1), (0.75, 0.5)):
                    yield name, n, x, speed, off


def run_cal(task):
    (name, n, x, speed, off), method = task
    seq, delta = grid.select_main.calibration(name)
    c = dict(
        dataset=name,
        n=n,
        cap_x=x,
        speed_x=speed,
        offset=off,
        capacity=round(e.cpu.calibrated_capacity(seq, n) * x),
        delta=round(delta / speed),
    )
    seq = seq[off : off + n]
    r = measure(seq, c) if method == NAME else w.measure(seq, c, method)
    fields = ("method", *w.METRICS, "starts", "partial_reads")
    return dict(**c, **{k: r[k] for k in fields})


def design(groups):
    paths = {c["data_sha256"]: path for c, path, _ in grid.holdout("all")}

    def priority(k):
        return (
            {"P1d": 0, "P1c": 1, "P1a": 2, "P1b": 3, "P1b-immediate": 4, "P1e": 5}[
                k[0]
            ],
            k,
        )

    for k in sorted(groups, key=priority):
        section, scenario, seed, _ = k
        if scenario == "clean":
            continue
        row = groups[k]["Ours"]
        c = {field: row[field] for field in ("dataset", "pack", "data_sha256")}
        c.update({field: int(row[field]) for field in ("n", "capacity", "delta")})
        yield k, (c, paths[c["data_sha256"]], int(row["turn"]), scenario, seed)


def paired(groups, k, out):
    section, scenario, seed, _ = k
    control = groups[k]
    orig = control["Ours"]
    fields = (
        "panel",
        "dataset",
        "pack",
        "n",
        "cap_x",
        "speed_x",
        "turn",
        "capacity",
        "delta",
        "data_sha256",
    )
    if int(orig["recoveries"]) != out["recoveries"]:
        raise ValueError("incomplete condition")
    refs = {
        "ours": "Ours",
        "single": w.ONE,
        "old_auto": "RF@auto",
        "old_16": "RF@16",
        "old_4096": "RF@4096",
        "mdd": "MDD-Base",
    }
    return dict(
        section=section,
        scenario=scenario,
        seed=seed,
        **{f: orig[f] for f in fields},
        **out,
        **{tag + "_us": int(control[name]["J_us"]) for tag, name in refs.items()},
        best_external_us=min(int(control[m]["J_us"]) for m in prior.STRICT),
        ours_pages=int(orig["read_pages"]),
        old_auto_pages=int(control["RF@auto"]["read_pages"]),
    )


def run_full(pool, folder):
    controls = prior.verified(CONTROL)
    tasks = list(design(controls))
    if len(tasks) != 665 + 1944 + 360:
        raise ValueError("incomplete P1 grid")
    rows = []
    primary = {}
    for i, (entry, out) in enumerate(
        zip(tasks, pool.map(run_case, (v for _, v in tasks), chunksize=2), strict=True),
        1,
    ):
        k = entry[0]
        rows.append(paired(controls, k, out))
        if k[0] == "P1d":
            primary[k[-1]] = out
        if i in (63, 665, 2609, len(tasks)) or i % 500 == 0:
            print(i, "of", len(tasks), flush=True)
            if i == 63:
                print(
                    "P1d totals",
                    {
                        f: sum(r[f] for r in rows)
                        for f in (
                            "J_us",
                            "ours_us",
                            "single_us",
                            "old_auto_us",
                            "mdd_us",
                        )
                    },
                    flush=True,
                )
    for k in controls:
        if k[1] == "clean":
            rows.append(paired(controls, k, primary[k[-1]]))
    for panel, n in {
        "P1a": 81,
        "P1b": 324,
        "P1c": 197,
        "P1d": 63,
        "P1b-immediate": 1944,
        "P1e": 378,
    }.items():
        subset = [r for r in rows if r["section"] == panel]
        if len(subset) != n:
            raise ValueError("incomplete panel")
        grid.bench.write_csv(folder / (panel + ".csv"), subset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("cal", "full"))
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    grid.select_main.verify_lock()
    grid.matrix.verify()
    original = grid.matrix.read(CONTROL / "manifest.json")
    if (
        original["sources"] != w.sources()
        or original["batch"] != 0
        or e.sha(PLUGIN) != FROZEN
    ):
        raise ValueError("changed whole-read controls or candidate")
    code = (
        w.sources()
        | e.sources(NAME, PLUGIN)
        | {
            e.relative(Path(__file__)): e.sha(Path(__file__)),
            e.relative(Path(prior.__file__)): e.sha(Path(prior.__file__)),
        }
    )
    info = dict(
        phase=args.phase,
        code=code,
        control=e.sha(CONTROL / "manifest.json"),
        calibration=grid.select_main.RULE["input_hashes"],
        batch=0,
    )
    folder = HERE / e.digest(info)[:12] / "results"
    folder.mkdir(exist_ok=True, parents=True)
    print(folder, flush=True)
    stamp = folder / "manifest.json"
    if stamp.exists():
        saved = grid.matrix.read(stamp)
        files = saved.pop("files")
        if saved != info or any(e.sha(folder / k) != h for k, h in files.items()):
            raise ValueError("changed report")
        print("verified existing results")
        return
    with ProcessPoolExecutor(args.jobs) as pool:
        if args.phase == "cal":
            trials = [(c, m) for c in calibrations() for m in CAL_METHODS]
            trials.sort(key=lambda t: -t[0][1])
            rows = list(pool.map(run_cal, trials))
            if len(rows) != 48 * len(CAL_METHODS):
                raise ValueError("wrong calibration size")
            grid.bench.write_csv(folder / "cal.csv", rows)
        else:
            run_full(pool, folder)
    if any(e.sha(e.ROOT / k) != h for k, h in code.items()):
        raise ValueError("source changed during replay")
    grid.matrix.dump(
        stamp, dict(**info, files={f.name: e.sha(f) for f in folder.glob("*.csv")})
    )


if __name__ == "__main__":
    main()
