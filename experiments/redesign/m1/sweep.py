"""Time-weighted concurrency over the released week. Each session counts at most once."""

import csv
import json
from array import array
from collections import Counter
from datetime import timedelta
from pathlib import Path

import numpy as np

import extract
from extract import END, OUT, START, merge, reduced
from fetch import SHA, sha

SERIES = ("live", "tools", "tools_without_llm")
CONTRACT = {
    "session_rows": 301026,
    "turns": 1189581,
    "llm": 9310255,
    "tools": 7767261,
    "function_calls": 8681190,
}


def subtract(batches, busy):
    """Subtract the model-active intervals from one session's merged tool intervals."""
    i = 0
    for left, right in batches:
        while i < len(busy) and busy[i][1] <= left:
            i += 1
        while i < len(busy) and busy[i][0] < right:
            a, b = busy[i]
            if left < a:
                yield left, a
            left = max(left, b)
            if left >= right:
                break
            i += 1
        if left < right:
            yield left, right


def collect():
    parts = []
    counts = Counter()
    for day in SHA:
        with np.load(reduced(day)) as block:
            if str(block["source"]) != SHA[day] or str(block["parser"]) != sha(Path(extract.__file__)):
                raise RuntimeError(f"Please run extract.py again for day {day}")
            counts.update(json.loads(str(block["counts"])))
            parts.append(tuple(block[k] for k in ("ids", "spans", "busy", "tools")))
    for key, value in CONTRACT.items():
        if counts[key] != value:
            raise ValueError((key, counts[key], value))
    freq = Counter(sid for ids, *_ in parts for sid in ids)
    counts["distinct_ids"] = len(freq)
    counts["multirow_ids"] = sum(v > 1 for v in freq.values())
    buffers = {key: array("q") for key in SERIES}

    def add(span, calls, batches):
        buffers["live"].extend(span)
        for left, right in batches:
            buffers["tools"].extend((left, right))
        for left, right in subtract(batches, calls):
            buffers["tools_without_llm"].extend((left, right))

    dup = {}
    for ids, spans, busy, tools in parts:
        i = j = 0
        for sid, (a, b, i1, j1) in zip(ids, spans.tolist(), strict=True):
            calls = busy[i:i1].tolist()
            batches = tools[j:j1].tolist()
            if freq[sid] == 1:
                add((a, b), calls, batches)
            else:
                info = dup.setdefault(sid, [a, b, [], []])
                info[0], info[1] = min(a, info[0]), max(b, info[1])
                info[2].extend(calls)
                info[3].extend(batches)
            i, j = i1, j1
    for a, b, calls, batches in dup.values():
        add((a, b), merge(calls), merge(batches))
    return counts, {k: np.frombuffer(v, dtype=np.int64).reshape(-1, 2) for k, v in buffers.items()}


def sweep(pairs, stop=END, width=300_000_000):
    """Group equal event times before scoring. Histogram weights are microseconds, not events."""
    starts, ends = pairs.clip(0, stop).T
    edges = np.arange(0, stop + 1, width, dtype=np.int64)
    if edges[-1] != stop or np.any(starts > ends):
        raise ValueError("Invalid horizon or intervals")
    # Insert bin boundaries as neutral events so no segment crosses a boundary.
    times = np.concatenate([starts, ends, edges])
    changes = np.zeros(len(times), dtype=np.int32)
    changes[: len(starts)] = 1
    changes[len(starts) : len(starts) + len(ends)] = -1
    order = np.argsort(times)
    times = times[order]
    durations = np.diff(times)
    states = changes[order].cumsum(dtype=np.int32)
    del order, changes
    valid = durations > 0
    if states[-1] != 0:
        raise ValueError("Open intervals")
    states = states[:-1][valid]
    durations = durations[valid]
    left = times[:-1][valid]
    if states.min() < 0 or int(states @ durations) != int((ends - starts).sum()):
        raise ValueError("Integrated concurrency disagrees with summed duration")
    hist = np.bincount(states, weights=durations).astype(np.int64)
    if hist.sum() != stop:
        raise ValueError("Time coverage")
    bins = left // width
    maxima = np.zeros(len(edges) - 1, dtype=np.int32)
    np.maximum.at(maxima, bins, states)
    avg = np.bincount(bins, weights=durations * states) / width
    idx = states.argmax()
    cumulative = hist.cumsum()
    stats = {f"p{q}": int(cumulative.searchsorted(stop * q // 100)) for q in [50, 90, 95, 99]}
    stats.update(
        peak=int(states[idx]),
        first_peak_utc=(START + timedelta(microseconds=int(left[idx]))).isoformat(),
        mean=round(float(avg.mean()), 6),
        at_least_128_pct=round(float(hist[128:].sum()) * 100 / stop, 6),
        at_least_1024_pct=round(float(hist[1024:].sum()) * 100 / stop, 6),
    )
    return stats, hist, avg, maxima


def write(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf8") as f:
        output = csv.DictWriter(f, fieldnames=list(rows[0]))
        output.writeheader()
        output.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    counts, values = collect()
    # Filter complete merged tool spans by *original* length before cutting at week boundaries.
    spans = values["tools"]
    short = spans[:, 1] - spans[:, 0] <= 60_000_000
    values["tools_le60"] = spans[short]
    length = np.maximum(0, np.minimum(spans[:, 1], END) - np.maximum(0, spans[:, 0]))
    counts["tool_spans_in_week"] = int((length > 0).sum())
    counts["long_spans_in_week"] = int(((length > 0) & ~short).sum())
    counts["tool_session_us"] = int(length.sum())
    counts["long_session_us"] = int(length[~short].sum())
    print(dict(counts), flush=True)
    summary = []
    cdf = []
    grid = [{"start_utc": (START + timedelta(minutes=i * 5)).isoformat()} for i in range(7 * 24 * 12)]
    for label, pairs in values.items():
        stats, hist, avg, peaks = sweep(pairs)
        summary.append(dict(series=label, **stats))
        print(label, stats, flush=True)
        for n, (us, total) in enumerate(zip(hist, hist.cumsum(), strict=True)):
            cdf.append(dict(series=label, n=n, duration_us=us, cdf=round(total / END, 10)))
        for row, mean, peak in zip(grid, avg, peaks, strict=True):
            row[f"{label}_mean"] = round(float(mean), 6)
            row[f"{label}_max"] = int(peak)
    for a, b in zip(SERIES, SERIES[1:]):
        assert all(r[a + "_mean"] >= r[b + "_mean"] and r[a + "_max"] >= r[b + "_max"] for r in grid)
    assert all(r["tools_mean"] >= r["tools_le60_mean"] for r in grid)
    write("copilot_counts.csv", [dict(counts)])
    write("copilot_summary.csv", summary)
    write("copilot_cdf.csv", cdf)
    write("copilot_5min.csv", grid)


if __name__ == "__main__":
    main()
