"""Verified CPU or single-GPU matrix. Run from experiments/lab with -m unified.run."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import csv
import json
from pathlib import Path
import shutil
import tempfile
from unified.audit.metrics import audit, require
from unified.policies.fast import compile_kernel
from unified.protocols.baseline import HERE, engine, check_inputs
from unified.protocols.copilot import CONFIG, PACKS, SIZES
from unified.protocols.trial import execute, write

PILOT = ("Ours", "MDD")


def matrix(backend, sizes, packs, names, repeats, lag, pilot=False):
    if backend == "sglang":
        for name in PILOT:
            yield dict(backend=backend, pack=packs[0], size=min(sizes), policy=name, repeat=0)
        if pilot:
            return
    for size in sizes:
        for j, pack in enumerate(packs):
            for rep in range(repeats if backend == "sglang" else 1):
                shift = (j + rep) % len(names)
                for name in names[shift:] + names[:shift]:
                    spec = dict(backend=backend, pack=pack, size=size, policy=name, repeat=rep)
                    if backend == "cpu":
                        spec["release_us"] = lag
                    elif name in PILOT and pack == packs[0] and size == min(sizes) and rep == 0:
                        continue
                    yield spec


def verify_trial(task):
    folder = execute(task)
    return folder, audit(folder)


def publish(output, records):
    rows, runs, pair, sources = [], {}, {}, {}
    for dest, report in records:
        record = json.loads((dest / "finished.json").read_text())
        key = dest.parent.name
        common = record["fingerprint"]
        spec = common["spec"]
        sources.update(common["sources"])
        entry = {k: spec[k] for k in ("backend", "pack", "size", "policy", "repeat")}
        condition = (spec["pack"], spec["size"])
        control = (report["warm"], report.get("outputs"))
        require(pair.setdefault(condition, control) == control,
                f"unmatched warm coverage or model outputs for {condition}")
        require(key not in runs, "duplicate result")
        runs[key] = dict(**entry, attempt=dest.name, raw=record["files"], input=common["input"],
                         warm=report["warm"], outputs=report.get("outputs"), skipped=report["skipped"])
        for cohort, metrics in report["cohorts"].items():
            rows.append(dict(**entry, cohort=cohort, **metrics, planning_ns=report["planning_ns"],
                             replans=report["replans"], decisions_verified=report["parity"],
                             capacity_skips=report["skipped"].get("capacity", 0),
                             owner_skips=report["skipped"].get("allocator_or_anchor", 0), run=key))
    output.mkdir(exist_ok=True, parents=True)
    rows.sort(key=lambda r: (r["size"], r["pack"], r["repeat"], r["policy"], r["cohort"]))
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    files = [HERE / "run.py", *sorted((HERE / "audit").glob("*.py"))]
    write(output / "manifest.json", dict(
        runs=runs, sources=sources, environment=common["environment"],
        options={k: v for k, v in spec.items() if k not in entry},
        report_sources={engine.relative(p): engine.sha(p) for p in files},
        summary=engine.sha(output / "summary.csv")))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("cpu", "sglang"), default="cpu")
    p.add_argument("--packs", nargs="+", choices=PACKS, default=list(PACKS))
    p.add_argument("--sizes", nargs="+", type=int, choices=SIZES, default=list(SIZES))
    p.add_argument("--policies", nargs="+", default=["Ours", "MDD", "Native", "TripleKV", "CacheWise"])
    p.add_argument("--repeat", type=int, choices=(3, 4, 5), default=3)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--release-us", type=int, default=CONFIG["page_us"])
    p.add_argument("--rust", choices=("auto", "on", "off"), default="auto")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--runtime", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--storage", type=Path)
    p.add_argument("--port", type=int, default=31077)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    # A physical server runs from its own attempt directory.
    args.policies = [k + ":" + str(Path(f).resolve(strict=True))
                     if sep and k in ("p1", "snapshot") else name
                     for name in args.policies for k, sep, f in [name.partition(":")]]
    for values in (args.packs, args.sizes, args.policies):
        if len(set(values)) != len(values):
            p.error("duplicate matrix axis")
    if args.workers < 1 or args.release_us < 0:
        p.error("invalid worker count or lag")
    if args.backend == "sglang" and args.workers != 1:
        p.error("P3 uses one server at a time")
    if args.pilot and args.backend != "sglang":
        p.error("the pilot is a P3 gate")
    check_inputs()
    specs = list(matrix(args.backend, args.sizes, args.packs, args.policies, args.repeat,
                        args.release_us, args.pilot))
    if args.dry_run:
        print(json.dumps(specs, indent=2))
        return
    settings = {}
    if args.backend == "sglang":
        from unified.backends.sglang.client import preflight
        if not all((args.runtime, args.model, args.storage)):
            p.error("P3 needs --runtime, --model and --storage")
        settings = dict(runtime=args.runtime.resolve(), model=args.model.resolve(),
                        storage=args.storage.resolve(), port=args.port)
        hardware = preflight(settings)
        settings["storage"].mkdir(parents=True, exist_ok=True)
        for spec in specs:
            spec["engine"] = hardware
    root = args.output.resolve()
    with tempfile.TemporaryDirectory(prefix="kv-kernel-") as tmp:
        kernel = None
        if args.rust == "on" or (args.rust == "auto" and shutil.which("rustc")):
            kernel = Path(tmp) / "order.so"
            stamp = compile_kernel(kernel)
            for spec in specs:
                spec["rust"] = stamp
        tasks = [(root, spec, kernel, settings) for spec in specs]
        records = []
        with ProcessPoolExecutor(args.workers) if args.workers > 1 else nullcontext() as pool:
            # Serial map is lazy. All subsequent P3 trials wait for the two pilot audits.
            for spec, (dest, report) in zip(specs, (pool.map if pool else map)(verify_trial, tasks)):
                records.append((dest, report))
                print(spec["pack"], spec["size"], spec["policy"], spec["repeat"],
                      report["parity"], dest, flush=True)
                if args.backend == "sglang" and len(records) == 2:
                    publish(root / "pilot", records)
        publish(root / "report", records)


if __name__ == "__main__":
    main()
