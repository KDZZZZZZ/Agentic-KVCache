"""Freeze disjoint six-transition Copilot session sequences for CPU simulation."""

import argparse
import gzip
import hashlib
import json
import statistics
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from math import isfinite
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "redesign" / "m1"))
from extract import records  # noqa: E402
from fetch import RELEASE, SHA, archive, sha  # noqa: E402

DEPTH = 6
SEED = "kv-lab/copilot/v1"
SPLITS = ("cal", "test1", "test2")
MODES = ("contained_full", "contained_90", "idle_full", "idle_90", "batch_full", "batch_90")


def interval(event):
    duration = event.get("duration_ms")
    if not event.get("timestamp") or duration is None or not isfinite(duration) or duration <= 0:
        return None
    stamp = datetime.fromisoformat(event["timestamp"])
    if stamp.tzinfo is None:
        return None
    start = round(stamp.timestamp() * 1_000_000)
    end = start + round(1000 * duration)
    return (start, end) if end > start else None


def sequences(turn):
    """Return first qualifying contiguous run per definition, without skipping bad edges."""
    calls = turn.get("llm_calls") or []
    batches = [b for b in turn.get("tool_batches") or [] if b.get("function_calls")]
    if len(calls) <= DEPTH or len(batches) < DEPTH:
        return {}
    times = [interval(c) for c in calls]
    tools = [interval(b) for b in batches]
    if None in times or None in tools:
        return {}
    if any(a[0] >= b[0] for a, b in zip(times, times[1:])):
        return {}
    ordered = sorted(zip(tools, batches), key=lambda item: item[0])
    cursor = 0
    runs: dict[str, list[tuple]] = {m: [] for m in MODES}
    found = {}
    for i, (x, z) in enumerate(zip(calls, calls[1:])):
        left, end = times[i]
        right, finish = times[i + 1]
        while cursor < len(ordered) and ordered[cursor][0][0] < left:
            cursor += 1
        first = cursor
        while cursor < len(ordered) and ordered[cursor][0][0] < right:
            cursor += 1
        if cursor - first != 1:
            for run in runs.values():
                run.clear()
            continue
        (start, stop), y = ordered[first]
        p = (x.get("tokens") or {}).get("prompt") or 0
        cached = (z.get("tokens") or {}).get("cached") or 0
        next_prompt = (z.get("tokens") or {}).get("prompt") or 0
        if not (x.get("model") and x["model"] == z.get("model")
                and x.get("result") == z.get("result") == y.get("result") == "Success"
                and z.get("initiator_type") == "agent"
                and x.get("message_id") and x["message_id"] == y.get("request_id")
                and 0 < cached <= next_prompt and p >= 64 and stop - start <= 60_000_000):
            for run in runs.values():
                run.clear()
            continue
        for mode, run in runs.items():
            if mode in found:
                continue
            pages = p // 64 if mode.endswith("full") else p * 9 // 640
            gap = right - end if mode.startswith("idle") else stop - start
            if (pages < 1 or cached < pages * 64 or not 0 < gap <= 60_000_000
                    or (mode.startswith("contained") and not end <= start < stop <= right)):
                run.clear()
                continue
            run.append((pages, gap, finish - right, start < end, stop > right))
            if len(run) == DEPTH:
                found[mode] = tuple(run)
    return found


def scan(day):
    path = archive(day)
    if sha(path) != SHA[day]:
        raise ValueError(path)
    selected = {}
    counts: Counter[str] = Counter()
    for session in records(path):
        counts["rows"] += 1
        sid = hashlib.sha256((SEED + "/" + session["session_id"]).encode()).hexdigest()
        if sid in selected:
            raise ValueError("Duplicate session")
        choices: dict[str, tuple] = {}
        for turn in session["turns"]:
            for mode, run in sequences(turn).items():
                choices.setdefault(mode, run)
        selected[sid] = choices
        counts.update(choices.keys())
    print(day, counts, flush=True)
    return selected

def bucket(n):
    return 0 if n <= 96 else 1 if n <= 192 else 2


def freeze(selected, days, size=1024):
    counts = Counter(m for choices in selected.values() for m in choices)
    mode = "idle_90"
    ids = sorted(sid for sid, choices in selected.items() if mode in choices)
    if len(ids) < size * 3:
        raise ValueError(counts)
    packs = {s: ids[i::3][:size] for i, s in enumerate(SPLITS)}
    cal = [r for sid in packs["cal"] for r in selected[sid][mode]]
    pooled = round(statistics.median(r[2] for r in cal))
    estimates = {}
    for b in range(3):
        values = [use for n, _, use, _, _ in cal if bucket(n) == b]
        estimates[str(b)] = round(statistics.median(values)) if values else pooled
    sets = {}
    for split, sids in packs.items():
        sets[split] = [
            dict(session_id=sid, records=[
                dict(n_pages=n, gap_us=g, use_us=u, u_hat_us=estimates[str(bucket(n))])
                for n, g, u, _, _ in selected[sid][mode]
            ]) for sid in sids
        ]
    meta = dict(
        dataset="Copilot", unit="projected 64-provider-token page", page_tokens=64,
        baseline_page_us=8796, anchor="Qwen 64-token equivalent transfer-cost scenario",
        source=RELEASE, revision="ghcp-coding-agent-2026",
        hashes={archive(day).name: SHA[day] for day in days},
        rows=len(selected), source_sessions=len(selected), depth=DEPTH,
        eligible_by_depth={str(DEPTH): len(ids)}, mode=mode,
        eligible_by_mode={m: counts[m] for m in MODES},
        pages="floor(0.9 * previous prompt / 64), checked against next cached volume",
        gap="previous model end to next model start, one intervening ID-matched tool start between model starts, gap and batch each <=60s",
        use="next model duration",
        basis="new", split_seed=SEED, eligible=len(ids),
        split_counts={s: len(ss) for s, ss in packs.items()}, unused_eligible=len(ids)-3*size,
        calibration="cal-only median use by pages <=96, <=192, >192, pooled cal median fallback",
        u_hat_by_bucket=estimates, sessions_shared_between_splits=0,
    )
    for split, sids in packs.items():
        rows = [r for sid in sids for r in selected[sid][mode]]
        print(split, "starts before model end", sum(r[3] for r in rows),
              "ends after next start", sum(r[4] for r in rows),
              "fully contained", sum(not (r[3] or r[4]) for r in rows), flush=True)
    return dict(**meta, sets=sets)


def write(doc):
    out = HERE / "copilot.json.gz"
    raw = json.dumps(doc, separators=(",", ":"), sort_keys=True).encode()
    with out.open("wb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as gz:
        gz.write(raw)
    meta = {k: v for k, v in doc.items() if k != "sets"}
    meta["file_sha256"] = sha(out)
    (HERE / "copilot.manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(meta, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--check", action="store_true", help="Compare all records against the freeze")
    args = parser.parse_args()
    days = (5, 6, 7)
    selected: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for part in pool.map(scan, days):
            if selected.keys() & part.keys():
                raise ValueError("Duplicate sessions across dates")
            selected.update(part)
    frozen = freeze(selected, days)
    if args.check:
        with gzip.open(HERE / "copilot.json.gz", "rt") as f:
            if json.load(f) != frozen:
                raise ValueError("Freeze differs from existing dataset")
    else:
        write(frozen)


