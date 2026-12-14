"""Verified CPU or single-GPU matrix. Run from experiments/lab with -m unified.run."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import AbstractContextManager, nullcontext
import csv
from itertools import product
import json
import random
from pathlib import Path
import shutil
import tempfile
from unified.audit.metrics import audit, require
from unified.executor.reclamation import MODES, protocol
from unified.policies.fast import compile_kernel
from unified.protocols.baseline import HERE, engine, check_inputs
from unified.protocols.chain import HOST_PAGES
from unified.protocols.copilot import CONFIG, PACKS, SIZES
from unified.protocols.trial import execute, write

def matrix(backend, sizes, packs, names, repeats, lag, pilot=False, tiers=None):
    if tiers and tuple(packs) == ("cal",) and not pilot:
        # Counterbalance each calibration screen without injecting extra policies.
        for size, tier, rep in product(sizes, tiers, range(repeats)):
            offset = (rep * 2) % len(names)
            for name in names[offset:] + names[:offset]:
                yield dict(backend=backend, pack="cal", size=size, policy=name, repeat=rep, tier=tier)
        return
    pilots = []
    main = "Ours"
    if backend == "sglang":
        for name in (main, "Native" if tiers else "MDD"):
            if name not in names:
                continue
            trial = dict(backend=backend, pack=packs[0], size=min(sizes), policy=name, repeat=0)
            if tiers:
                trial["tier"] = tiers[0]
            pilots.append(trial)
            yield trial
        if pilot:
            if not pilots:
                raise ValueError("no pilot policy selected")
            return
    # Complete one matched pass at every size before repeating any condition.
    rounds = range(repeats if backend == "sglang" else 1)
    for rep, (j, pack), (i, tier), (pos, size) in product(
            rounds, enumerate(packs), enumerate(tiers or [None]), enumerate(sizes)):
        shift = (j if backend == "cpu" else rep) % len(names)
        order = names[shift:] + names[:shift]
        if tiers:
            # Reverse each seeded permutation across the two L2 tiers.
            random.Random(f"417/{size}/{pack}/{rep}").shuffle(order)
            if size == min(sizes) and not (j or rep):
                order.sort(key=lambda n: {main: 0, "Native": 1}.get(n, 2))
            if i % 2:
                order.reverse()
        elif backend == "sglang" and (pos * len(packs) + j) % 2:
            # Pair each rotation with its reverse in the next condition.
            order.reverse()
        for name in order:
            spec = dict(backend=backend, pack=pack, size=size, policy=name, repeat=rep)
            if backend == "cpu":
                spec["release_us"] = lag
            if tier:
                spec["tier"] = tier
            if spec not in pilots:
                yield spec


def verify_trial(task):
    folder = execute(task)
    return folder, audit(folder)


def check_pair(pair, spec, report):
    condition = (spec["pack"], spec["size"], spec.get("tier"))
    control = (report["warm"], report.get("outputs"))
    require(pair.setdefault(condition, control) == control,
            f"unmatched warm coverage or model outputs for {condition}")


def publish(output, records):
    rows, runs, sources = [], {}, {}
    pair: dict = {}
    for dest, report in records:
        record = json.loads((dest / "finished.json").read_text())
        key = dest.parent.name
        common = record["fingerprint"]
        spec = common["spec"]
        sources.update(common["sources"])
        entry = {k: spec[k] for k in ("backend", "pack", "size", "policy", "repeat")}
        if "tier" in spec:
            entry["tier"] = spec["tier"]
        if "reclaim" in spec:
            rule = protocol(spec["policy"], spec["reclaim"])
            require(spec["respect_order"] == rule.respect_order, "wrong predecessor constraint")
            entry.update(reclaim=spec["reclaim"], effective_reclaim=rule.mode, respect_order=rule.respect_order)
        check_pair(pair, spec, report)
        require(key not in runs, "duplicate result")
        runs[key] = dict(**entry, attempt=dest.name, raw=record["files"], input=common["input"],
                         warm=report["warm"], outputs=report.get("outputs"), skipped=report["skipped"])
        for cohort, metrics in report["cohorts"].items():
            rows.append(dict(**entry, cohort=cohort, **metrics, planning_ns=report["planning_ns"],
                             replans=report["replans"], decisions_verified=report["parity"],
                             capacity_skips=report["skipped"].get("capacity", 0),
                             owner_skips=report["skipped"].get("allocator_or_anchor", 0), run=key))
    output.mkdir(exist_ok=True, parents=True)
    rows.sort(key=lambda r: (r["size"], r["pack"], r.get("tier"), r["repeat"], r["policy"], r["cohort"]))
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    files = [HERE / "run.py", *sorted((HERE / "audit").glob("*.py"))]
    write(output / "manifest.json", dict(
        runs=runs, sources=sources, environment=common["environment"],
        options={k: v for k, v in spec.items() if k not in entry},
        report_sources={engine.relative(p): engine.sha(Path(__file__) if p == HERE / "run.py" else p)
                        for p in files},
        summary=engine.sha(output / "summary.csv")))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("cpu", "sglang"), default="cpu")
    p.add_argument("--reclaim", choices=MODES, default="plan",
                   help="executor fallback for unprotected pages, independent of the policy output")
    p.add_argument("--packs", nargs="+", choices=(*PACKS, "cal"))
    p.add_argument("--sizes", nargs="+", type=int, choices=(32, *SIZES), default=list(SIZES))
    p.add_argument("--chain", action="store_true", help="six recoveries per client, local 1.5B protocol")
    p.add_argument("--tiers", nargs="+", choices=HOST_PAGES)
    p.add_argument("--max-running", type=int, choices=(16, 24, 32, 48))
    p.add_argument("--admission", choices=("fcfs", "ready", "plan"),
                   help="six-turn admission order (default: ready recoveries first, then FCFS)")
    p.add_argument("--profile", type=Path, help="frozen local page and occupancy estimates for --chain")
    p.add_argument("--policies", nargs="+", default=["Ours", "MDD", "Native", "TripleKV", "CacheWise"])
    p.add_argument("--repeat", type=int, choices=(1, 2, 3, 4, 5), default=3)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--release-us", type=int, default=CONFIG["page_us"])
    p.add_argument("--rust", choices=("auto", "on", "off"), default="auto")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--runtime", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--storage", type=Path)
    p.add_argument("--port", type=int, default=31077)
    p.add_argument("--dry-run", action="store_true")
    subset = p.add_mutually_exclusive_group()
    subset.add_argument("--pilot", action="store_true")
    subset.add_argument("--first-pass", action="store_true",
                        help="one paired run per policy and size on the first input and capacity")
    args = p.parse_args()
    if args.chain and args.backend != "sglang":
        p.error("six-turn client requires SGLang")
    if (args.tiers or args.profile or args.admission) and not args.chain:
        p.error("tiers, profile and admission order require --chain")
    if args.max_running and args.backend != "sglang":
        p.error("--max-running requires SGLang")
    args.packs = args.packs or list(PACKS[:2] if args.chain else PACKS)
    if args.repeat < 3 and (args.packs != ["cal"] or not args.chain or args.pilot):
        p.error("short screens are reserved for --chain --packs cal without --pilot")
    if ("cal" in args.packs and args.packs != ["cal"]) or (32 in args.sizes and args.packs != ["cal"]):
        p.error("run calibration separately and reserve 32 for calibration")
    if args.chain:
        args.tiers = args.tiers or list(HOST_PAGES)
    if args.first_pass:
        if args.backend != "sglang" or args.packs == ["cal"]:
            p.error("--first-pass requires a non-calibration SGLang run")
        args.packs = args.packs[:1]
        args.tiers = args.tiers[:1] if args.tiers else None
        args.repeat = 1
    # A physical server runs from its own attempt directory.
    args.policies = [k + ":" + str(Path(f).resolve(strict=True))
                     if sep and k in ("p1", "snapshot") else name
                     for name in args.policies for k, sep, f in [name.partition(":")]]
    for values in (args.packs, args.sizes, args.policies, args.tiers or []):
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
                        args.release_us, args.pilot, args.tiers))
    for spec in specs:
        spec["reclaim"] = args.reclaim
        spec["respect_order"] = protocol(spec["policy"], args.reclaim).respect_order
        if args.chain or args.max_running:
            spec["max_running"] = args.max_running or 16
        if args.chain:
            spec["admission"] = args.admission or "ready"
    if args.profile:
        profile = json.loads(args.profile.read_text())
        if any(type(profile.get(k)) is not int or profile[k] <= 0 for k in ("page_us", "hold_us")):
            p.error("invalid page or occupancy estimate")
        for spec in specs:
            spec["profile"] = dict(page_us=profile["page_us"], hold_us=profile["hold_us"],
                                   sha256=engine.sha(args.profile))
    if args.dry_run:
        print(json.dumps(specs, indent=2))
        return
    root = args.output.resolve()
    frozen = (HERE / "runs/shared-six").resolve()
    if root.is_relative_to(frozen) and (frozen / "first_pass/manifest.json").is_file():
        p.error("P3-v1 is frozen. Use python -B -m p3_v1 run NAME for new comparisons.")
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
    with tempfile.TemporaryDirectory(prefix="kv-kernel-") as tmp:
        kernel = None
        if args.rust == "on" or (args.rust == "auto" and shutil.which("rustc")):
            kernel = Path(tmp) / "order.so"
            stamp = compile_kernel(kernel)
            for spec in specs:
                spec["rust"] = stamp
        tasks = [(root, spec, kernel, settings) for spec in specs]
        records = []
        pairs: dict = {}
        workers: AbstractContextManager = nullcontext()
        if args.workers > 1:
            workers = ProcessPoolExecutor(args.workers)
        with workers as pool:
            # Serial map is lazy. All subsequent P3 trials wait for the two pilot audits.
            for spec, (dest, report) in zip(specs, (pool.map if pool else map)(verify_trial, tasks)):
                check_pair(pairs, spec, report)
                records.append((dest, report))
                print(spec["pack"], spec["size"], spec["policy"], spec["repeat"],
                      report["parity"], dest, flush=True)
                if args.backend == "sglang" and (args.pilot or args.packs != ["cal"]) and len(records) == 2:
                    publish(root / "pilot", records)
                if (args.backend == "sglang" and not (args.pilot or args.first_pass) and args.packs != ["cal"]
                        and len(records) == len(args.sizes) * len(args.policies)):
                    publish(root / "first_pass", records)
        publish(root / ("first_pass" if args.first_pass else "report"), records)


if __name__ == "__main__":
    main()
