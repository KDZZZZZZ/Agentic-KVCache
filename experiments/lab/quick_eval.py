"""CPU-only candidate screen. Reuse the locked calibration controls, never the holdouts."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile

import bench
import engine as e
import matrix
import select_main as selection
from screen_static import measure, validation

sys.path.insert(0, str(e.LAB.parent))
import check_algorithm_index as index  # noqa: E402

ROOT = e.LAB / "screen"
CONTROLS = ("Ours", "MDD-Base")


def candidates():
    registry = dict.fromkeys(e.methods.NAMES, None) | index.plugins()
    names = set(re.findall(r"^\| `([^`]+)` \|", index.GUIDE.read_text(encoding="utf8"), re.M))
    return {k: registry[k] for k in sorted(names & registry.keys()) if k not in e.EXTERNAL}


def spec_for(name, path):
    lock = selection.verify_lock()
    if lock["main"] != "Ours":
        raise ValueError("Review comparison controls after changing the main planner")
    return dict(method=name, planner=e.sources(name, path), baseline=lock["checksums"],
                inputs=selection.RULE["input_hashes"], fresh900=validation.FRESH_SHA256,
                code={p: e.sha(e.LAB / p) for p in ("quick_eval.py", "screen_static.py", "select_main.py", "validation.py")},
                protocol="cal-3x2x3-paired-v1", python=sys.version, cpu=selection.RULE["cpu"])


def references():
    with (selection.ROOT / "calibration.csv").open(encoding="utf8") as src:
        rows = [r for r in csv.DictReader(src) if r["method"] in CONTROLS]
    expected = {(s, n, x, m) for s in selection.SOURCES for n in selection.RULE["n"]
                for x in selection.RULE["capacities"] for m in CONTROLS}
    controls = {(r["data"], int(r["n"]), float(r["cap_x"]), r["method"]): int(r["J_us"]) for r in rows}
    if set(controls) != expected or len(rows) != len(expected):
        raise ValueError("Missing or duplicate calibration control")
    return controls


def closed(name, path, spec):
    controls = references()
    rows = []
    for data in selection.SOURCES:
        source = matrix.resolve(data)
        cal, delta = selection.calibration(data)
        for n in selection.RULE["n"]:
            for x in selection.RULE["capacities"]:
                cap = round(e.cpu.calibrated_capacity(cal, n) * x)
                case = dict(data_sha256=spec["inputs"][data], pack="cal", n=n, capacity=cap, delta=delta)
                task = dict(case=case, method=name, sources=spec["planner"],
                            execution=e.execution(name, True, 0, selection.RULE["batch"]))
                out = e.run((task, source, path))
                if out["recoveries"] != 6 * n or out["J_us"] < 0:
                    raise ValueError("Incomplete six-turn replay")
                row = dict(data=data, n=n, cap_x=x, capacity=cap, delta=delta, J_us=out["J_us"],
                           replans=out["replans"], recoveries=out["recoveries"], read_pages=out["read_pages"])
                row.update({m: controls[data, n, x, m] for m in CONTROLS})
                rows.append(row)
    return rows


def compare(rows):
    summary = []
    for control in CONTROLS:
        for data in (*selection.SOURCES, "ALL"):
            group = [r for r in rows if data == "ALL" or r["data"] == data]
            total = sum(r["J_us"] for r in group)
            base = sum(r[control] for r in group)
            diffs = [r[control] - r["J_us"] for r in group]
            summary.append(dict(data=data, control=control, conditions=len(group), J_us=total,
                                reference_us=base, saved_us=base - total,
                                reduction_pct=100 * (1 - total / base) if base else None,
                                wins=sum(d > 0 for d in diffs), ties=diffs.count(0),
                                losses=sum(d < 0 for d in diffs), worst_extra_us=max(0, -min(diffs))))
    return summary


def evaluate(name, path, folder, spec):
    static = measure(name, path, folder)
    rows = closed(name, path, spec)
    summary = compare(rows)
    bench.write_csv(folder / "closed.csv", rows)
    bench.write_csv(folder / "summary.csv", summary)
    ratios = [r["J_us"] / r["reference_us"] for r in summary
              if r["control"] == "MDD-Base" and r["data"] != "ALL" and r["reference_us"]]
    if spec_for(name, path) != spec:
        raise ValueError("Experiment changed during execution")
    result = dict(static=static, macro_ratio=statistics.mean(ratios) if len(ratios) == 3 else None,
                  all=[r for r in summary if r["data"] == "ALL"])
    files = {p.name: e.sha(p) for p in folder.glob("*.csv")}
    matrix.dump(folder / "manifest.json", dict(spec=spec, result=result, files=files,
                                               checksum=e.digest([spec, result, files])))


def verified(folder, spec):
    info = matrix.read(folder / "manifest.json")
    files = info["files"]
    if (info["spec"] != spec or e.digest([spec, info["result"], files]) != info["checksum"]
            or set(files) != {"fresh.csv", "timing.csv", "closed.csv", "summary.csv"}
            or any(e.sha(folder / f) != checksum for f, checksum in files.items())):
        raise ValueError(f"Screen record changed: {folder}")
    return info["result"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--seconds", type=int, default=90, help="CPU-only wall-time limit per new method")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    registry = candidates()
    if not args.names:
        print("Registered ordering methods:", ", ".join(registry))
        return
    if args.seconds <= 0:
        parser.error("Use a positive time limit")
    for name in dict.fromkeys(args.names):
        if name not in registry:
            parser.error(f"{name!r} needs an indexed order planner or a dedicated protocol")
        path = registry[name]
        spec = spec_for(name, path)
        if args.worker:
            evaluate(name, path, args.worker, spec)
            return
        folder, spec = record_for(spec)
        if folder.exists():
            result = verified(folder, spec)
            print(name, "cached", folder)
        else:
            print(name, "new", folder, flush=True)
            if args.dry_run:
                continue
            ROOT.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=ROOT) as raw:
                stage = Path(raw) / "results"
                stage.mkdir()
                cmd = [sys.executable, "-B", __file__, "--worker", str(stage), name]
                try:
                    subprocess.run(cmd, check=True, timeout=args.seconds, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
                except subprocess.TimeoutExpired:
                    print(f"{name} exceeded {args.seconds} s. Incomplete, no score.", flush=True)
                    continue
                result = publish(stage, folder, spec)
        print(json.dumps(result, ensure_ascii=False), flush=True)


def record_for(spec):
    """Reuse 115d538 records only when the entire scoring implementation is unchanged."""
    import hashlib

    folder = ROOT / e.digest(spec)[:16]
    if not folder.exists():
        # The original driver fingerprint also included the CLI and directory rename.
        core = Path(__file__).read_bytes().partition(b"def main():")[0]
        if hashlib.sha256(core).hexdigest() == "42c19f6286adc459f8c1efe90d6d51b7a3c32b0304f5813e11a7b2a571399004":
            old = "1deea6f0405e0ff3d283cb90c13311b861453949820f989e63e59c3ba0baa830"
            previous = dict(spec, code={**spec["code"], "quick_eval.py": old})
            archived = ROOT / e.digest(previous)[:16]
            if archived.exists():
                return archived, previous
    return folder, spec


def publish(stage, folder, spec):
    """Let the first complete, valid result win a race between identical runs."""
    import errno

    result = verified(stage, spec)
    try:
        stage.rename(folder)
    except OSError as exc:
        if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not folder.is_dir():
            raise
        winner = verified(folder, spec)
        for name in ("fresh.csv", "closed.csv", "summary.csv"):
            if e.sha(stage / name) != e.sha(folder / name):
                raise ValueError(f"Concurrent runs disagree: {folder / name}") from exc
        return winner
    return result


if __name__ == "__main__":
    main()
