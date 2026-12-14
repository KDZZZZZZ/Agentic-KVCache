"""Expand the independent axes and checkpoint one finished decision method at a time."""

import csv
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import engine as e

LOCK = e.LAB / "frozen.json"


def dump(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False) as tmp:
        json.dump(content, tmp, ensure_ascii=False, allow_nan=False, indent=2)
    os.replace(tmp.name, path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def verify():
    locked = read(LOCK)
    for filename, expected in locked.items():
        if e.sha(e.ROOT / filename) != expected:
            raise ValueError(f"Frozen data changed: {filename}")
    return len(locked)


def archived():
    """Reuse paired native rows and separately verified controls with both flags on."""
    records = {}
    locked = read(LOCK)
    inputs = {}
    base = e.methods.CPU / "results" / "refresh"
    for data in e.BASE_DATA:
        root = base / data
        meta, runs = root / "manifest.json", root / "runs.csv"
        for path in (meta, runs):
            if e.sha(path) != locked[e.relative(path)]:
                raise ValueError(f"Frozen data changed: {path}")
        info = read(meta)
        inputs[info["dataset"]] = info
        with runs.open(encoding="utf8") as f:
            for r in csv.DictReader(f):
                key = (
                    info["dataset_sha256"],
                    r["pack"],
                    int(r["concurrency"]),
                    int(r["capacity_pages"]),
                    int(r["page_us"]),
                    r["policy"],
                    info["batch"],
                    r["policy"] == "Ours",
                )
                metrics: dict[str, float | int | str] = {
                    k: float(r[k]) if k == "plan_cpu_ms" else int(r[k]) for k in e.METRICS
                }
                records[key] = info["source_sha256"], metrics
    for path in (base / "manifest.json", base / "matched_manifest.json", base / "matched.csv"):
        if e.sha(path) != locked[e.relative(path)]:
            raise ValueError(f"Frozen data changed: {path}")
    controls = read(base / "matched_manifest.json")
    if controls["reference_manifest_sha256"] != e.sha(base / "manifest.json"):
        raise ValueError("Mismatched reference for paired controls")
    with (base / "matched.csv").open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            if r["policy"] not in controls["unmodified_order_rules"]:
                continue
            info = inputs[r["dataset"]]
            key = (
                info["dataset_sha256"],
                r["pack"],
                int(r["concurrency"]),
                int(r["capacity_pages"]),
                int(r["page_us"]),
                r["policy"],
                16,
                True,
            )
            metrics = {k: int(r[k]) if k in r else "" for k in e.METRICS}
            records[key] = info["source_sha256"], metrics
    return records


def frozen_result(spec, records):
    if "prediction" in spec:
        return None  # The archived refresh ran with the original time inputs.
    cfg, case, name = spec["execution"], spec["case"], spec["method"]
    if (
        cfg["turn"]
        or name not in e.cpu.POLICIES
        or cfg["policy"] != name
        or cfg["respect_order"] != cfg["refresh_on_return"]
    ):
        return None
    key = (
        case["data_sha256"],
        case["pack"],
        case["n"],
        case["capacity"],
        case["delta"],
        name,
        cfg["batch"],
        cfg["respect_order"],
    )
    if key not in records:
        return None
    sources, metrics = records[key]
    if any(
        sources.get(Path(p).name) != value
        for p, value in spec["sources"].items()
        if Path(p).name not in ("methods.py", "engine.py", "catalog.py")
    ):
        return None
    return metrics


def resolve(data):
    for folder in (e.LAB / "datasets", e.methods.CPU.parent / "data"):
        candidate = folder / f"{data}.json.gz"
        if candidate.is_file():
            return candidate.resolve()
    return Path(data).resolve(strict=True)


def expand(args, methods):
    tasks, skipped = {}, []
    hashes = {name: e.sources(name, ext) for name, ext in methods.items()}
    for source in args.data:
        path = resolve(source)
        data_hash = e.sha(path)
        doc, packs = e.dataset(path, data_hash)
        cal = packs["cal"]
        if not cal:
            raise ValueError(f"Empty calibration: {path}")
        tests = args.pack or [p for p in packs if p != "cal"]
        if "cal" in tests or not tests or set(tests) - packs.keys():
            raise ValueError(f"Invalid test pack for {path}: {tests}")
        for pack, n, mult, speed, turn in product(tests, args.n, args.capacity, args.speed, args.turn):
            if args.legacy_grid and speed != 1 and (n, mult) != (16, 1):
                continue
            seq = packs[pack][:n]
            ref = e.cpu.calibrated_capacity(cal, min(n, len(cal)))
            if n > len(cal):
                ref = ref * n / len(cal)
            cap = max(1, round(mult * ref))
            delta = max(1, round(doc["baseline_page_us"] / speed))
            case = dict(
                dataset=doc.get("dataset", path.stem),
                data_sha256=data_hash,
                pack=pack,
                n=n,
                cap_x=mult,
                speed_x=speed,
                capacity=cap,
                delta=delta,
                turn=turn,
                calibration="scaled" if n > len(cal) else "direct",
            )
            reason = None
            if len(seq) < n:
                reason = "insufficient distinct sessions"
            elif args.legacy_grid and n > len(cal):
                reason = "insufficient original calibration"
            elif turn and min(map(len, seq)) < turn:
                reason = "turn unavailable"
            elif any(t.pages > cap for s in seq for t in (s if not turn else [s[turn - 1]])):
                reason = "request exceeds capacity"
            if reason:
                skipped.append(dict(**case, reason=reason))
                continue
            for name, ext in methods.items():
                cfg = e.execution(name, args.matched, turn, args.batch)
                spec = dict(case=case, method=name, execution=cfg, sources=hashes[name])
                tasks[e.digest(spec)] = (spec, path, ext)
    return tasks, skipped


def cached(path, key):
    record = read(path)
    if e.digest(record["spec"]) != key or e.digest([key, record["metrics"]]) != record["checksum"]:
        raise ValueError(f"Invalid cached record: {path}")
    return record["metrics"]


def evaluate(tasks, directory, workers, dry=False, *, worker=e.run):
    prior = archived() if any(t[0]["method"] in e.cpu.POLICIES for t in tasks.values()) else {}
    results, missing = {}, []
    hits = 0
    for key, (spec, _, _) in tasks.items():
        old = frozen_result(spec, prior)
        path = directory / f"{key}.json"
        if old is not None:
            hits += 1
            results[key] = ("refresh", old)
        elif path.exists():
            results[key] = ("lab", cached(path, key))
        else:
            missing.append(key)
    print(
        f"rows={len(tasks)} refresh={hits} cached={len(results) - hits} new={len(missing)}", flush=True
    )
    if dry or not missing:
        return results
    missing.sort(key=lambda k: -tasks[k][0]["case"]["n"])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(worker, tasks[k]): k for k in missing}
        for i, future in enumerate(as_completed(jobs), 1):
            key = jobs[future]
            metrics = future.result()
            dump(
                directory / f"{key}.json",
                dict(spec=tasks[key][0], metrics=metrics, checksum=e.digest([key, metrics])),
            )
            results[key] = ("lab", metrics)
            if i % max(1, len(missing) // 10) == 0 or i == len(missing):
                print(f"completed {i}/{len(missing)}", flush=True)
    return results
