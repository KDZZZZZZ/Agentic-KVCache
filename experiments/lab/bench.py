"""Incremental local replay. Explicit arguments only, no hardware experiments."""

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path

import engine as e
import matrix


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", nargs="+", default=list(e.BASE_DATA))
    p.add_argument("--pack", nargs="+")
    p.add_argument(
        "--methods", nargs="+", default=None, help="Use 'core' for the 13 original paired methods"
    )
    p.add_argument("--plugin", type=Path, action="append", default=[])
    p.add_argument("--n", nargs="+", type=int, default=[8])
    p.add_argument("--capacity", nargs="+", type=float, default=[0.5])
    p.add_argument("--speed", nargs="+", type=float, default=[1.0])
    p.add_argument(
        "--turn",
        nargs="+",
        type=int,
        default=[0],
        help="0 = full closed loop. 1,... = single ordered snapshot",
    )
    p.add_argument(
        "--matched", action="store_true", help="Enable the same two controls for every ordered planner"
    )
    p.add_argument(
        "--legacy-grid",
        action="store_true",
        help="Use original N, capacity and speed grid instead of individual axes",
    )
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--tag", default="scratch")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--list", action="store_true")
    p.add_argument("--verify", action="store_true")
    return p


def prepare(args):
    if args.legacy_grid:
        args.n = list(e.cpu.CONCURRENCY)
        args.capacity = [float(m) for m in e.cpu.CAPACITY]
        args.speed = [0.5, 1.0, 2.0]
    if any(
        x <= 0 or not math.isfinite(x)
        for x in [args.batch, args.jobs, *args.n, *args.capacity, *args.speed]
    ):
        raise ValueError("All resource axes and worker counts must be positive and finite.")
    if min(args.turn) < 0 or (0 in args.turn and any(args.turn)):
        raise ValueError("Use separate reports for closed loop and ordered snapshots.")
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.tag):
        raise ValueError("Tag accepts ASCII letters, digits, '_' and '-'.")
    names = args.methods or ([] if args.plugin else ["Ours", "MDD-Exact"])
    if "core" in names:
        names = [m for m in names if m != "core"] + list(e.cpu.POLICIES)
    plans = dict.fromkeys(names)
    for name in plans:
        e.methods.policy(name)
    for path in args.plugin:
        if path.stem in e.methods.NAMES or path.stem in plans:
            raise ValueError(f"Duplicate or reserved name: {path.stem}")
        plans[path.stem] = path.resolve(strict=True)
    return matrix.expand(args, plans)


def pairs(rows, metric):
    groups: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        groups[row["method"]][row["condition"]] = row
    for subject, one in groups.items():
        for control, two in groups.items():
            if subject == control:
                continue
            if one.keys() != two.keys():
                raise ValueError("Incomplete pairing")
            datasets = sorted({v["dataset"] for v in one.values()})
            for data in datasets + (["ALL"] if len(datasets) > 1 else []):
                sample = [
                    (row[metric], two[k][metric])
                    for k, row in one.items()
                    if data == "ALL" or data == row["dataset"]
                ]
                left, right = map(sum, zip(*sample))
                yield dict(
                    dataset=data,
                    metric=metric,
                    subject=subject,
                    control=control,
                    conditions=len(sample),
                    wins=sum(a < b for a, b in sample),
                    ties=sum(a == b for a, b in sample),
                    losses=sum(a > b for a, b in sample),
                    both_zero=sum(a == b == 0 for a, b in sample),
                    subject_total_us=left,
                    control_total_us=right,
                    reduction_pct=round(100 * (1 - left / right), 6) if right else "",
                )


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)


def report(tasks, skips, results, tag):
    rows = []
    for key, (spec, _, _) in tasks.items():
        provenance, out = results[key]
        case, cfg = spec["case"], spec["execution"]
        rows.append(
            dict(
                condition=e.digest(case),
                **case,
                method=spec["method"],
                mode=cfg["mode"],
                batch=cfg.get("batch", ""),
                refresh=cfg.get("refresh_on_return", ""),
                protect=cfg.get("respect_order", ""),
                **out,
                origin=provenance,
                record=key,
            )
        )
    metric = "ordered_J_us" if rows and rows[0]["turn"] else "J_us"
    run_id = e.digest([list(tasks), skips, [row["origin"] for row in rows]])
    out = e.LAB / "results" / tag / run_id[:12]
    manifest = out / "manifest.json"
    if manifest.exists():
        previous = matrix.read(manifest)
        if previous["id"] != run_id or any(e.sha(out / k) != v for k, v in previous["files"].items()):
            raise ValueError(f"Report modified: {out}")
        return out
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "runs.csv", rows)
    write_csv(out / "summary.csv", list(pairs(rows, metric)))
    write_csv(out / "skipped.csv", skips)
    info = dict(
        id=run_id,
        metric=metric,
        rows=len(rows),
        skipped=len(skips),
        files={k: e.sha(out / k) for k in ("runs.csv", "summary.csv", "skipped.csv")},
        data={e.relative(p): s["case"]["data_sha256"] for s, p, _ in tasks.values()},
        sources={s["method"]: s["sources"] for s, _, _ in tasks.values()},
        execution={s["method"]: s["execution"] | {"turn": "see runs.csv"} for s, _, _ in tasks.values()},
    )
    matrix.dump(manifest, info)
    return out


def main():
    args = parser().parse_args()
    if args.list:
        print(*e.methods.NAMES, sep="\n")
        return
    cache = e.LAB / "cache"
    if args.verify:
        print("locked files", matrix.verify())
        for f in cache.glob("*.json"):
            matrix.cached(f, f.stem)
        print("verified cache", len(list(cache.glob("*.json"))))
        reports = list((e.LAB / "results").glob("*/*/manifest.json"))
        for f in reports:
            for name, checksum in matrix.read(f)["files"].items():
                if e.sha(f.parent / name) != checksum:
                    raise ValueError(f"Report file modified: {f.parent / name}")
        print("verified reports", len(reports))
        return
    tasks, skips = prepare(args)
    print(f"conditions={len({e.digest(s['case']) for s, _, _ in tasks.values()})} skipped={len(skips)}")
    results = matrix.evaluate(tasks, cache, args.jobs, args.dry_run)
    if not args.dry_run:
        print(report(tasks, skips, results, args.tag))


if __name__ == "__main__":
    main()
