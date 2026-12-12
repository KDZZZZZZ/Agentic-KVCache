"""Reduce pinned Copilot release files to per-session event intervals in the external cache."""

import argparse
import gzip
import json
import math
import tarfile
import time
from array import array
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from fetch import CACHE, SHA, archive, sha

try:
    from orjson import loads
except ImportError:
    from json import loads

START = datetime(2026, 6, 1, tzinfo=timezone.utc)
DAY = 86_400_000_000
END = 7 * DAY
OUT = Path(__file__).resolve().parent / "results"


def intervals(entries, label, counts):
    """Follow AzurePublicDataset trace_loader.py. The recorded timestamp starts the event."""
    pairs = []
    for event in entries:
        # The Azure loader counts only batches containing at least one function call.
        if label == "tools" and not event.get("function_calls"):
            counts["empty_batches"] += 1
            continue
        counts[label] += 1
        if label == "tools":
            counts["function_calls"] += len(event.get("function_calls") or [])
        duration = event.get("duration_ms")
        if not event.get("timestamp") or duration is None or not math.isfinite(duration) or duration < 0:
            counts[f"{label}_invalid"] += 1
            continue
        stamp = datetime.fromisoformat(event["timestamp"])
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        elapsed = stamp - START
        left = elapsed.days * DAY + elapsed.seconds * 1_000_000 + elapsed.microseconds
        right = left + round(1000 * duration)
        if left < 0 or right > END:
            counts[f"{label}_crosses_window"] += 1
        if left == right:
            counts[f"{label}_zero"] += 1
        pairs.append((left, right))
    return pairs


def merge(pairs):
    result = []
    for start, end in sorted(pairs):
        if start >= end:
            continue
        if result and start <= result[-1][1]:
            if end > result[-1][1]:
                result[-1] = (result[-1][0], end)
        else:
            result.append((start, end))
    return result


def records(path):
    with tarfile.open(path, mode="r|gz", bufsize=1024 * 1024) as content:
        for member in content:
            if member.isfile() and member.name.endswith(".jsonl.gz"):
                stream = content.extractfile(member)
                if stream is None:
                    raise ValueError(member.name)
                with gzip.GzipFile(fileobj=stream) as shard:
                    for line in shard:
                        yield loads(line)


def reduced(day):
    return CACHE / f"intervals-{day:02}.npz"


def extract(task):
    day, wait, force = task
    path = archive(day)
    dest = reduced(day)
    if not force and dest.exists():
        with np.load(dest) as f:
            if str(f["source"]) == SHA[day] and str(f["parser"]) == sha(Path(__file__)):
                return
    deadline = time.monotonic() + wait
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(3)
    if sha(path) != SHA[day]:
        raise ValueError(path)
    counts = Counter()
    ids = []
    spans = array("q")
    busy = array("q")
    tools = array("q")
    for s in records(path):
        counts["session_rows"] += 1
        calls = []
        batches = []
        for t in s["turns"]:
            counts["turns"] += 1
            calls.extend(intervals(t.get("llm_calls") or [], "llm", counts))
            batches.extend(intervals(t.get("tool_batches") or [], "tools", counts))
        events = calls + batches
        if not events:
            counts["empty"] += 1
            continue
        ids.append(s["session_id"])
        assert ids[-1]
        for rows, buf in ((calls, busy), (batches, tools)):
            for start, end in merge(rows):
                buf.extend([start, end])
        spans.extend(
            [min(a for a, b in events), max(b for a, b in events), len(busy) // 2, len(tools) // 2]
        )

    def matrix(values, n):
        return np.frombuffer(values, dtype=np.int64).reshape(-1, n)

    tmp = dest.with_suffix(".partial.npz")
    np.savez(
        tmp,
        source=SHA[day],
        parser=sha(Path(__file__)),
        ids=np.asarray(ids, dtype="S"),
        spans=matrix(spans, 4),
        busy=matrix(busy, 2),
        tools=matrix(tools, 2),
        counts=json.dumps(counts, sort_keys=True),
    )
    tmp.replace(dest)
    print(day, dict(counts), len(set(ids)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--wait", type=int, default=0, help="Seconds to wait for each background download"
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(extract, [(d, args.wait, args.force) for d in (6, 7, 1, 2, 4, 3, 5)]))
