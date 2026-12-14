"""Report the 28-wave scale experiment or a separately archived supplement."""
import argparse
import csv
from itertools import accumulate
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

from .baseline import HERE, Baseline
from .runner import require
from .runtime import activate, sha
from .scale import INPUTS, METHODS, ROOT, SUPPLEMENTS, validate

OUT = HERE / "results/scale-v1"
EXTERNAL = ("MDD", "CacheWise", "TripleKV", "Native")


def paired(rows, supplement=None):
    """Compare per size and stage. MDD-Exact is an internal control."""
    expected = METHODS + ((supplement,) if supplement else ())
    candidates = (supplement,) if supplement else ("Ours", "Rank-Frontier", "MDD-Exact")
    require(len(rows) == len(expected) * len(INPUTS) * 2, "incomplete or duplicate scale rows")
    for stage in ("a", "b"):
        field = "first_us" if stage == "b" else "ready_us"
        for size in INPUTS:
            costs = {r["policy"]: r[field] for r in rows if r["stage"] == stage and r["size"] == size}
            require(costs.keys() == set(expected) and min(costs.values()) > 0, "incomplete scale group")
            best = min(EXTERNAL, key=costs.__getitem__)
            for label in candidates:
                for name, value in costs.items():
                    if name != label:
                        yield dict(stage=stage, size=size, metric=field, policy=label, reference=name,
                                   policy_us=costs[label], reference_us=value,
                                   gain_pct=round(100 * (1 - costs[label] / value), 5),
                                   best_external=best)


def check_client(folder, evidence, row):
    # Independently sum only calls 1..6. Check the initial calls separately.
    requests, = [folder / name for name in evidence if name.endswith("/requests.json")]
    replies = json.loads(requests.read_bytes())["replies"]
    restores = [r for r in replies if not r["rid"].endswith("-0")]
    require(len(restores) == row["n"] and len(replies) * 6 == 7 * row["n"]
            and sum(r["first"] - r["due"] for r in restores) == row["first_us"], "TTFT mismatch")
    require(row["ready_us"] == sum(row[k] for k in
            ("wait_during_get_us", "wait_during_publish_us", "wait_outside_io_us")), "wait accounting")
    edges = sorted(event for r in replies for event in ((r["sent"], 1), (r["finished"], -1)))
    peak = max(accumulate(delta for _, delta in edges))
    return sum(r["sent"] - r["due"] for r in restores), peak


def collect(methods=METHODS):
    files, results, summary = {}, {}, []
    for stage in ("a", "b"):
        # Rebuild identities against the two archive trees and verify each raw hash.
        subprocess.run([sys.executable, "-B", "-m", "p3_v1.scale", "verify", "--stage", stage,
                        "--policies", *methods],
                       cwd=HERE.parent, check=True)
        for size in INPUTS:
            ref = None
            for name in methods:
                folder = ROOT / stage / str(size) / name
                path = folder / "result.json"
                record = json.loads(path.read_bytes())
                key, row = record["identity"], record["metrics"]
                validate(key, row, ref)
                ref = row
                rel = path.relative_to(ROOT).as_posix()
                results[rel] = dict(sha256=sha(path), identity=key, warm=row.get("warm"),
                                    outputs=row.get("outputs"), raw=record["evidence"])
                files[rel] = results[rel]["sha256"]
                for member, expected in record["evidence"].items():
                    files[(folder / member).relative_to(ROOT).as_posix()] = expected
                stats = dict(stage=stage, size=size, policy=name, recoveries=row["n"],
                             ready_us=row["ready_us"], admission_us=row["admission_us"],
                             queue_us=row["admission_us"] - row["ready_us"], first_us=row.get("first_us"),
                             decisions=row["decisions"], planning_ns=row["planning_ns"],
                             mean_plan_us=round(row["planning_ns"] / row["decisions"] / 1000, 3),
                             read_pages=row["read_pages"])
                for k in ("peak_pending", "peak_missing", "reread_pages", "wanted_pages", "accepted_pages",
                          "written_pages", "verified_pages", "available_pages", "get_us", "write_us"):
                    stats[k] = row.get(k)
                client = check_client(folder, record["evidence"], row) if stage == "b" else (None, None)
                stats["return_to_send_us"], stats["peak_client_inflight"] = client
                summary.append(stats)
    return results, files, summary


def pressure(methods=METHODS):
    """Measure the actual planning set separately from client concurrency."""
    from unified.core.events import events
    from unified.core.state import Snapshot
    from unified.policies.lab import project

    for size in INPUTS:
        for name in methods:
            folder = ROOT / "b" / str(size) / name
            record = json.loads((folder / "result.json").read_bytes())
            row = record["metrics"]
            log, = [f for f in record["evidence"] if f.endswith("/events.jsonl.gz")]
            require(sha(folder / log) == record["evidence"][log], "event log changed")
            pending = missing = returned = projected = decisions = 0
            for e in events(folder / log):
                if e["kind"] != "decision":
                    continue
                decisions += 1
                state = Snapshot.decode(e["snapshot"])
                wait = state.pending
                cold = [r for r in wait if not r.ready]
                pending = max(pending, len(wait))
                missing = max(missing, len(cold))
                returned = max(returned, sum(state.returned(r) for r in cold))
                if name not in ("Native", "CacheWise", "TripleKV"):
                    projected = max(projected, len(project(state)[0]))
            require((pending, missing, decisions) == (row["peak_pending"], row["peak_missing"], row["decisions"]),
                    "inconsistent event peaks")
            yield dict(size=size, policy=name, peak_pending=pending, peak_missing=missing,
                       peak_returned_missing=returned, peak_projected=projected or None,
                       decisions=decisions, events_sha256=record["evidence"][log])


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def backup(files, dest: Path):
    """Keep private raw data local. Never replace an existing backup."""
    import hashlib
    if not dest.exists():
        tmp = dest.with_suffix(".partial")
        with ZipFile(tmp, "x", compresslevel=2) as z:
            for member in sorted(files):
                z.write(ROOT / member, member, ZIP_STORED if member.endswith(".gz") else ZIP_DEFLATED)
        tmp.rename(dest)
    with ZipFile(dest) as z:
        require(sorted(z.namelist()) == sorted(files), "unexpected archive members")
        for member, expected in files.items():
            with z.open(member) as f:
                h = hashlib.sha256()
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
                require(h.hexdigest() == expected, f"changed {member}")
    dest.with_suffix(".sha256").write_text(f"{sha(dest)}  {dest.name}\n", encoding="utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--supplement", choices=SUPPLEMENTS, help="pair four new waves with the frozen seven methods")
    options = p.add_mutually_exclusive_group()
    options.add_argument("--archive", action="store_true")
    options.add_argument("--pressure", action="store_true", help="recompute P3b queue peaks from event streams")
    args = p.parse_args()
    methods = (args.supplement,) if args.supplement else METHODS
    out = OUT.with_name(f"{OUT.name}-{args.supplement.lower()}") if args.supplement else OUT
    out.mkdir(parents=True, exist_ok=True)
    if args.pressure:
        with tempfile.TemporaryDirectory() as tmp:
            activate(Baseline(), "b", Path(tmp))
            write_csv(out / "pressure.csv", list(pressure(methods)))
        return
    results, files, rows = collect(methods)
    controls = []
    if args.supplement:
        manifest = json.loads((OUT / "manifest.json").read_bytes())
        require(sha(OUT / "summary.csv") == manifest["tables"]["summary.csv"], "changed scale controls")
        with (OUT / "summary.csv").open(encoding="utf8", newline="") as f:
            for r in csv.DictReader(f):
                controls.append(dict(stage=r["stage"], size=int(r["size"]), policy=r["policy"],
                                     first_us=int(r["first_us"] or 0), ready_us=int(r["ready_us"])))
    pairs = list(paired(controls + rows, args.supplement))
    tables = ["summary.csv", "paired.csv"]
    if (out / "pressure.csv").is_file():
        with (out / "pressure.csv").open(encoding="utf8", newline="") as f:
            peaks = list(csv.DictReader(f))
        expected = {file.split("/")[1] + "/" + file.split("/")[2]: h for file, h in files.items()
                    if file.startswith("b/") and file.endswith("/events.jsonl.gz")}
        require(len(peaks) == len(expected) == len(INPUTS) * len(methods) and expected ==
                {r["size"] + "/" + r["policy"]: r["events_sha256"] for r in peaks},
                "pressure.csv does not match these logs")
        tables.append("pressure.csv")
    if args.archive:
        backup(files, out / "evidence.zip")
    write_csv(out / "summary.csv", rows)
    write_csv(out / "paired.csv", pairs)
    report = dict(protocol="P3-v1-scale", parent=Baseline().lock, results=results,
                  tables={name: sha(out / name) for name in tables})
    if args.supplement:
        report.update(supplement=args.supplement, controls_sha256=sha(OUT / "manifest.json"))
    (out / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf8")
    print(len(rows), "waves,", sum(r["recoveries"] for r in rows), "recoveries,", len(files), "files")


if __name__ == "__main__":
    main()
