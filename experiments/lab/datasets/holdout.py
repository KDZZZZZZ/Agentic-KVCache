"""Freeze held-out replay groups, reusing the original per-source calibration."""

import argparse
import csv
import gzip
import hashlib
import json
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

import copilot as cp

HERE = Path(__file__).resolve().parent
TARGET = HERE / "holdout"
BASE = HERE.parents[1] / "redesign" / "data"
DAYS = (1, 2, 3)
XL = ("freeinference", "tracelab")


def read(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return json.load(f)


def parent(stem):
    source = HERE / f"{stem}.json.gz"
    manifest = json.loads((HERE / f"{stem}.manifest.json").read_text(encoding="utf8"))
    if cp.sha(source) != manifest["file_sha256"]:
        raise ValueError(f"Unverified parent: {source}")
    return read(source), manifest["file_sha256"]


def session_ids(items):
    return {s["session_id"] for s in items}


def pack(doc, digest, sets, **fields):
    counts = {key: len(rows) for key, rows in sets.items()}
    if len(session_ids(s for rows in sets.values() for s in rows)) != sum(counts.values()):
        raise ValueError("Overlapping split")
    meta = {
        k: doc[k]
        for k in (
            "dataset",
            "source",
            "revision",
            "hashes",
            "unit",
            "page_tokens",
            "baseline_page_us",
            "anchor",
            "depth",
            "pages",
            "gap",
            "use",
            "calibration",
            "u_hat_by_bucket",
            "split_seed",
        )
    }
    meta.update(fields)
    return dict(
        **meta,
        basis="holdout",
        parent_sha256=digest,
        split_counts=counts,
        sets=sets,
        sessions_shared_between_splits=0,
    )


def expanded(stem):
    doc, digest = parent(stem + "_xl")
    base = BASE / f"{stem}.json.gz"
    if cp.sha(base) != doc["parent_sha256"]:
        raise ValueError(base)
    original = read(base)["sets"]
    if original["cal"] != doc["sets"]["cal"]:
        raise ValueError("Calibration data changed")
    seen = session_ids(s for k, rows in original.items() if k != "cal" for s in rows)
    pool = doc["sets"]["test1"]
    pilot = session_ids(pool[:128])
    if not seen <= session_ids(pool):
        raise ValueError("Unexpected XL ancestry")
    remainder = [s for s in pool if s["session_id"] not in seen | pilot]
    if len(remainder) < 384:
        raise ValueError("Need three 128-session test groups")
    sets = dict(
        cal=original["cal"], test1=remainder[:128], test2=remainder[128:256], test3=remainder[256:]
    )
    return pack(
        doc,
        digest,
        sets,
        original_sha256=doc["parent_sha256"],
        test_order_salt=doc["test_order_salt"],
        old_test_sessions=len(seen),
        pilot_closed_sessions=len(pilot),
        old_and_pilot_overlap=len(seen & pilot),
        excluded_union=len(seen | pilot),
        source_pool=len(pool),
        scope="Unseen in closed-loop comparison only. XL previously used for ordered snapshots.",
    )


def copilot(parts):
    doc, digest = parent("copilot")
    excluded = session_ids(s for rows in doc["sets"].values() for s in rows)
    estimates = doc["u_hat_by_bucket"]
    sets = {"cal": doc["sets"]["cal"]}
    details: dict[str, dict] = {}
    all_ids: set[str] = set()
    for day, part in zip(DAYS, parts, strict=True):
        if all_ids.intersection(part):
            raise ValueError("Repeated session in Copilot date partitions")
        all_ids.update(part)
        split = f"test{day}"
        ids = sorted(
            sid for sid, choices in part.items() if "idle_90" in choices and sid not in excluded
        )
        if len(ids) < 1024:
            raise ValueError("Not enough unseen qualifying sessions")
        sessions = []
        contained = early = late = 0
        for sid in ids[:1024]:
            records = []
            for n, gap, use, began_before, ended_after in part[sid]["idle_90"]:
                records.append(
                    dict(n_pages=n, gap_us=gap, use_us=use, u_hat_us=estimates[str(cp.bucket(n))])
                )
                contained += int(not (began_before or ended_after))
                early += int(began_before)
                late += int(ended_after)
            sessions.append(dict(session_id=sid, records=records))
        sets[split] = sessions
        details[split] = dict(
            partition=cp.archive(day).name,
            source_sessions=len(part),
            all_prior_id_matches=len(excluded.intersection(part)),
            eligible_after_exclusions=len(ids),
            eligible_by_mode={m: sum(m in v for v in part.values()) for m in cp.MODES},
            selected_fully_contained=contained,
            selected_started_early=early,
            selected_ended_late=late,
        )
    return pack(
        doc,
        digest,
        sets,
        mode="idle_90",
        source_sessions=len(all_ids),
        partitions=details,
        calibration_hashes=doc["hashes"],
        hashes={cp.archive(d).name: cp.SHA[d] for d in DAYS},
        excluded_id_set_size=len(excluded),
        scope="Disjoint June 1-3 test partitions, calibration from June 5-7. Controlled model gaps.",
    )


def gap_windows(turn):
    """Identify six consecutive model gaps with the original, relaxed or no time limits."""
    calls = turn.get("llm_calls") or []
    batches = [b for b in turn.get("tool_batches") or [] if b.get("function_calls")]
    if len(calls) <= cp.DEPTH or len(batches) < cp.DEPTH:
        return
    times = [cp.interval(c) for c in calls]
    tools = [cp.interval(b) for b in batches]
    if None in times or None in tools or any(a[0] >= b[0] for a, b in zip(times, times[1:])):
        return
    ordered = sorted(zip(tools, batches), key=lambda t: t[0][0])
    starts = [interval[0] for interval, _ in ordered]
    run: list[tuple[int, int]] = []
    for first, second, a, b in zip(times, times[1:], calls, calls[1:]):
        begin = bisect_left(starts, first[0])
        end = bisect_left(starts, second[0])
        gap = second[0] - first[1]
        if end - begin != 1 or gap <= 0:
            run.clear()
            continue
        (x, y), tool = ordered[begin]
        pages = ((a.get("tokens") or {}).get("prompt") or 0) * 9 // 640
        nxt = b.get("tokens") or {}
        if not (
            a.get("model")
            and a["model"] == b.get("model")
            and a.get("result") == b.get("result") == tool.get("result") == "Success"
            and b.get("initiator_type") == "agent"
            and a.get("message_id")
            and a["message_id"] == tool.get("request_id")
            and pages >= 1
            and pages * 64 <= (nxt.get("cached") or 0) <= (nxt.get("prompt") or 0)
        ):
            run.clear()
            continue
        run.append((gap, y - x))
        if len(run) >= cp.DEPTH:
            yield run[-cp.DEPTH :]


def sensitivity(day):
    """Separate descriptive sample, using one first eligible run per session and mode."""
    path = cp.archive(day)
    if cp.sha(path) != cp.SHA[day]:
        raise ValueError(path)
    doc = read(TARGET / "copilot.json.gz")
    split = f"test{day}"
    tests = {s["session_id"]: [r["gap_us"] for r in s["records"]] for s in doc["sets"][split]}
    cutoff = 60_000_000
    counts: Counter[str] = Counter()
    for session in cp.records(path):
        counts["source_sessions"] += 1
        sid = hashlib.sha256((cp.SEED + "/" + session["session_id"]).encode()).hexdigest()
        found: dict[str, list[int]] = {}
        for turn in session["turns"]:
            for window in gap_windows(turn):
                gaps = [g for g, _ in window]
                found.setdefault("uncapped", gaps)
                if max(gaps) <= cutoff:
                    found.setdefault("gap_capped_only", gaps)
                if max(d for _, d in window) <= cutoff:
                    found.setdefault("batch_capped_only", gaps)
                    if max(gaps) <= cutoff:
                        found.setdefault("both_capped", gaps)
                if "both_capped" in found:
                    break
            if "both_capped" in found:
                break
        if sid in tests:
            if tests[sid] != found.get("both_capped"):
                raise ValueError("Capped window differs from original extraction")
            counts["verified_test_ids"] += 1
        counts.update(found.keys())
        if "uncapped" in found:
            uncapped = found["uncapped"]
            long = [gap for gap in uncapped if gap > cutoff]
            counts["first_uncapped_with_long_gap"] += int(bool(long))
            counts["uncapped_transitions"] += len(uncapped)
            counts["long_transitions"] += len(long)
            counts["total_gap_us"] += sum(uncapped)
            counts["long_gap_us"] += sum(long)
    meta = doc["partitions"][split]
    if (
        counts["both_capped"] != meta["eligible_by_mode"]["idle_90"]
        or counts["source_sessions"] != meta["source_sessions"]
        or counts["verified_test_ids"] != len(tests)
    ):
        raise ValueError("Inconsistent gap counts")
    print(split, counts, flush=True)
    return dict(partition=path.name, **counts)


def profiles(doc):
    for split, sessions in doc["sets"].items():
        for i, turns in enumerate(zip(*(s["records"] for s in sessions), strict=True), 1):
            yield dict(
                dataset=doc["dataset"],
                split=split,
                turn=i,
                sessions=len(sessions),
                page_tokens=doc["page_tokens"],
                total_pages=sum(r["n_pages"] for r in turns),
                median_pages=median(r["n_pages"] for r in turns),
                median_growth_from_turn1_pages=median(
                    r["n_pages"] - s["records"][0]["n_pages"] for r, s in zip(turns, sessions)
                ),
                median_gap_us=median(r["gap_us"] for r in turns),
                median_use_us=median(r["use_us"] for r in turns),
            )


def write(stem, doc):
    TARGET.mkdir(exist_ok=True)
    path = TARGET / f"{stem}.json.gz"
    raw = json.dumps(doc, separators=(",", ":"), sort_keys=True).encode()
    with path.open("wb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as gz:
        gz.write(raw)
    meta = {k: v for k, v in doc.items() if k != "sets"}
    meta["file_sha256"] = cp.sha(path)
    (TARGET / f"{stem}.manifest.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    with (TARGET / f"{stem}.profiles.csv").open("w", encoding="utf8", newline="") as out:
        records = list(profiles(doc))
        writer = csv.DictWriter(out, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(stem, doc["split_counts"], meta["file_sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--only", choices=(*XL, "copilot", "sensitivity"))
    args = parser.parse_args()
    for name in XL:
        if args.only in (None, name):
            write(name, expanded(name))
    if args.only in (None, "copilot"):
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            write("copilot", copilot(pool.map(cp.scan, DAYS)))
    if args.only in (None, "sensitivity"):
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            report = list(pool.map(sensitivity, DAYS))
        (TARGET / "copilot.sensitivity.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf8", newline="\n"
        )
