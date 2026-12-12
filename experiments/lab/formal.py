"""Frozen P1c/d and P2b grids. Decisions are cached independently of the report."""

import argparse
from copy import deepcopy
from itertools import product
from pathlib import Path

import bench
import engine as e
import fast_mia
import matrix
import select_main

LAB = e.LAB
HOLD = LAB / "datasets" / "holdout"
NATIVE = (*e.cpu.POLICIES, "MDD-Guard")
CONTROLS = ("Ours", "MDD-Exact", "EDD-Exact", "Marginal+guard", "E+guard", "NoReturnGuard")
STATIC = ("Ours", "MDD-Exact", "EDD-Exact", "MDD-Guard")
POINTS = [(x, 1.0) for x in (0.5, 0.75, 1.0, 1.25, 1.5)] + [(0.75, 0.5), (0.75, 2.0)]
DATA = ("copilot", "freeinference", "tracelab")
# Capacity, speed and N for linked P1c / high concurrency protocols.
CORE = [(n, float(x), 1.0) for n, x in product(e.cpu.CONCURRENCY, e.cpu.CAPACITY)]
CORE += [(16, 1.0, v) for v in (0.5, 2.0)]


def plans(names):
    return {m: None if m in e.methods.NAMES else LAB / "planners" / f"{m}.py" for m in names}


def grid(kind, sources=DATA, additions=None):
    tasks, omitted = {}, []
    for data in sources:
        order = kind == "ordered"
        matched = kind in ("matched", "same-state")
        names = STATIC if order else CONTROLS if matched else NATIVE
        if kind == "same-state":
            names = (*CONTROLS, "MDD-Guard")
        points = CORE if kind == "p1c" else []
        if matched:
            points = CORE[:]
        if kind != "p1c":
            sizes = ([256, 512, 1024] if data == "copilot" else [256, 512]) if order else [128]
            points += [(n, x, b) for n in sizes for x, b in POINTS]
        if order and data != "copilot":
            source = matrix.resolve(data + "_xl")
        else:
            source = HOLD / f"{data}.json.gz"
        frozen = matrix.read(source.with_name(source.name.replace(".json.gz", ".manifest.json")))
        if e.sha(source) != frozen["file_sha256"]:
            raise ValueError(f"Invalid data: {source}")
        for n, x, b in points:
            args = argparse.Namespace(
                data=[str(source)],
                pack=None,
                n=[n],
                capacity=[x],
                speed=[b],
                turn=range(1, 7) if order or kind == "same-state" else [0],
                matched=matched,
                legacy_grid=kind == "p1c",
                batch=16,
            )
            # Grid was defined above. Do not apply the legacy filter to high concurrency.
            requested = plans(names)
            if additions:
                requested.update(additions)
            part, skip = matrix.expand(args, requested)
            tasks.update(part)
            omitted.extend(skip)
    if kind in ("p1c", "p1d"):
        scorer = e.sha(fast_mia.SOURCE)
        for spec, _, _ in tasks.values():
            if spec["method"] == "MIA-style":
                spec["mia_source"] = scorer
        tasks = {e.digest(t[0]): t for t in tasks.values()}
    return tasks, omitted


def variants(tasks):
    """Ours without one execution control. Keep the original dispatch."""
    out = {}
    for spec, path, ext in tasks.values():
        if spec["method"] != "Ours":
            continue
        for flag in ("refresh_on_return", "respect_order"):
            mod = deepcopy(spec)
            mod["execution"][flag] = False
            out[e.digest(mod)] = (mod, path, ext)
    return out


def check_selection():
    if select_main.verify_lock()["main"] != "Ours":
        raise ValueError("Review ablations after a main method change")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "kind", choices=("p1c", "p1d", "ordered", "matched", "same-state", "execution"), nargs="+"
    )
    p.add_argument("--data", nargs="+", choices=DATA, default=list(DATA))
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--exclude", nargs="+", default=[])
    p.add_argument("--only", nargs="+")
    p.add_argument("--add", nargs="+", choices=e.methods.NAMES, default=[])
    p.add_argument("--plugin", type=Path, action="append", default=[])
    args = p.parse_args()
    additions = plans(args.add)
    for path in args.plugin:
        if path.stem in (*e.methods.NAMES, *CONTROLS, *additions):
            p.error(f"Reserved or duplicate planner name: {path.stem}")
        additions[path.stem] = path.resolve(strict=True)
    if additions and any(kind not in ("p1c", "p1d", "ordered") for kind in args.kind):
        p.error(
            "Use --add and --plugin with p1c, p1d or ordered. Matched ablations use the locked method."
        )
    check_selection()
    for kind in args.kind:
        tasks, skip = grid("matched" if kind == "execution" else kind, args.data, additions)
        if kind == "execution":
            tasks = variants(tasks)
        tasks = {
            k: t
            for k, t in tasks.items()
            if t[0]["method"] not in args.exclude and (not args.only or t[0]["method"] in args.only)
        }
        if not tasks:
            raise ValueError("Empty grid")
        counts = len({e.digest(t[0]["case"]) for t in tasks.values()})
        print(kind, "conditions", counts, "ineligible", len(skip), flush=True)
        frozen = dict(
            kind=kind,
            conditions=counts,
            skips=skip,
            keys=list(tasks),
            main_lock=e.sha(LAB / "selection/lock.json"),
        )
        folder = LAB / "protocols" / kind
        file = folder / f"{e.digest(frozen)[:16]}.json"
        if not args.dry_run and not file.exists():
            matrix.dump(file, frozen)
        results = matrix.evaluate(tasks, LAB / "cache", args.jobs, args.dry_run, worker=fast_mia.run)
        if args.dry_run or args.only or args.exclude or args.data != list(DATA):
            continue
        if kind == "execution":
            tasks, _ = grid("matched", args.data)
            ours = {k: t for k, t in tasks.items() if t[0]["method"] == "Ours"}
            controls = variants(ours)
            results.update(matrix.evaluate(ours, LAB / "cache", args.jobs))
            tasks = deepcopy(ours | controls)
            for k, (spec, _, _) in tasks.items():
                if k in controls:
                    spec["method"] = (
                        "NoRefresh" if not spec["execution"]["refresh_on_return"] else "NoProtection"
                    )
        target = bench.report(tasks, skip, results, "formal-" + kind)
        print(target, flush=True)


if __name__ == "__main__":
    main()
