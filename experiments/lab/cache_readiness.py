"""Audit cache loss and readiness in the frozen P1c/d replays, without changing any policy."""

import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from unittest.mock import patch

import engine as e
import fast_mia
import formal
import matrix

GRIDS = {"p1c": "f9c16abf17bd", "p1d": "40c2a30c6faa"}
METHODS = (*e.EXTERNAL, "Rank-Frontier")
OUT = e.LAB / "results" / "formal-readiness"
CHECK = ("J_us", "recoveries", "read_pages", "replans", "makespan_us", "sum_jct_us")
FIELDS = (
    "on_time",
    "lost_full",
    "never_full",
    "evicted_turns",
    "early_evicted_turns",
    "evicted_late_turns",
    "hot_start",
    "needed",
    "due_missing",
    "due_lost",
    "due_unfilled",
    "due_lost_initial",
    "due_lost_prefetched",
    "timely_reads",
    "timely_evicted",
    "timely_evicted_before_due",
    "started_early",
    "crossing",
    "hot_evicted",
    "late_evicted",
    "rereads",
    "evicted_pages",
    "lost_full_wait_us",
    "never_full_wait_us",
    "late_no_prior_eviction",
    "late_no_prior_eviction_us",
)


def count_events(traces, capacity, out):
    """Per-turn resident prefix = surviving initial + timely reads + late reads."""
    n = [seq[0].pages for seq in traces]
    hot = e.simulator.warm(n, capacity)
    due = [seq[0].gap for seq in traces]
    early = [0] * len(n)
    late = [0] * len(n)
    initial = hot.copy()
    peak = hot.copy()
    at_due = hot.copy()
    hit = [False] * len(n)
    prior = [False] * len(n)
    counts = Counter(dict.fromkeys(FIELDS, 0))
    counts["hot_start"] = sum(hot)
    lane = None
    victims = set()
    for event in out["events"]:
        kind, i, now = event["event"], event["i"], event["at"]
        if kind == "tool_wait":
            n[i] = traces[i][event["turn"]].pages
            due[i] = event["deadline"]
            initial[i] = hot[i] = peak[i] = at_due[i] = event["resident"]
            counts["hot_start"] += hot[i]
            early[i] = late[i] = 0
            hit[i] = prior[i] = False
        elif kind == "read_start":
            if i in victims or lane is not None:
                raise ValueError("Unexpected self-eviction or concurrent reads")
            victims.clear()
            lane = (i, event["pages"], now)
            if now < due[i]:
                counts["started_early"] += event["pages"]
        elif kind == "read_complete":
            size = event["pages"]
            if not lane or lane[:2] != (i, size):
                raise ValueError("Invalid completion")
            if now <= due[i]:
                early[i] += size
                counts["timely_reads"] += size
                at_due[i] += size
                peak[i] = max(peak[i], at_due[i])
            else:
                late[i] += size
                if lane[2] < due[i]:
                    counts["crossing"] += size
            lane = None
        elif kind == "evict":
            victims.add(i)
            hit[i] = True
            size = event["pages"]
            # Eviction trims the suffix. A lost copy must be read again in this turn.
            lost_late = min(size, late[i])
            lost_early = min(size - lost_late, early[i])
            lost_hot = size - lost_late - lost_early
            late[i] -= lost_late
            early[i] -= lost_early
            hot[i] -= lost_hot
            if hot[i] < 0 or size <= 0:
                raise ValueError("Invalid suffix loss")
            counts["late_evicted"] += lost_late
            counts["timely_evicted"] += lost_early
            counts["hot_evicted"] += lost_hot
            counts["evicted_pages"] += size
            if now < due[i]:
                prior[i] = True
                counts["timely_evicted_before_due"] += lost_early
                at_due[i] -= size
        elif kind == "resume":
            wait = now - due[i]
            if (
                event["due"] != due[i]
                or wait < 0
                or hot[i] + early[i] + late[i] != n[i]
                or not 0 <= at_due[i] <= peak[i] <= n[i]
                or (wait == 0) != (at_due[i] == n[i])
            ):
                raise ValueError(f"Inconsistent deadline or prefix: {event}")
            counts["needed"] += n[i]
            counts["due_missing"] += n[i] - at_due[i]
            counts["due_lost"] += peak[i] - at_due[i]
            # A page belongs to its initial category even if it was reloaded and lost again.
            counts["due_lost_initial"] += max(0, initial[i] - at_due[i])
            counts["due_lost_prefetched"] += peak[i] - max(initial[i], at_due[i])
            counts["due_unfilled"] += n[i] - peak[i]
            counts["evicted_turns"] += hit[i]
            counts["early_evicted_turns"] += prior[i]
            counts["evicted_late_turns"] += hit[i] and wait > 0
            counts["late_no_prior_eviction"] += not prior[i] and wait > 0
            if not prior[i]:
                counts["late_no_prior_eviction_us"] += wait
            label = "on_time" if wait == 0 else "lost_full" if peak[i] == n[i] else "never_full"
            counts[label] += 1
            if wait:
                counts[label + "_wait_us"] += wait
        elif kind not in ("release", "refresh", "read_denied"):
            raise ValueError(f"Unexpected event: {kind}")
    c = counts
    c["rereads"] = c["late_evicted"] + c["timely_evicted"]
    consistent = (
        not victims
        and lane is None
        and c["on_time"] == out["zeros"]
        and c["on_time"] + c["lost_full"] + c["never_full"] == out["recoveries"]
        and c["lost_full_wait_us"] + c["never_full_wait_us"] == out["J_us"]
        and c["evicted_pages"] == out["evicted_pages"]
        and c["needed"] - c["hot_start"] + c["evicted_pages"] == out["read_pages"]
        and c["timely_reads"] + c["crossing"] == c["started_early"]
        and c["due_lost_initial"] + c["due_lost_prefetched"] == c["due_lost"]
        and c["due_lost_prefetched"] <= c["timely_evicted_before_due"]
        and c["due_lost_initial"] <= c["hot_evicted"]
        and c["due_lost"] + c["due_unfilled"] == c["due_missing"]
    )
    if not consistent:
        raise ValueError("Replay conservation check failed")
    return dict(c)


def audit(task):
    result = {}
    replay = e.simulator.simulate

    def observe(traces, capacity, *args, **kwargs):
        out = replay(traces, capacity, *args, actions=True, **kwargs)
        result.update(count_events(traces, capacity, out))
        return out

    with patch.object(e.simulator, "simulate", observe):
        measured = fast_mia.run(task)
    return {**{k: measured[k] for k in CHECK}, **result}


def inputs():
    plan = {}
    for grid, run in GRIDS.items():
        folder = e.LAB / "results" / ("formal-" + grid) / run
        ref = folder / "runs.csv"
        if e.sha(ref) != matrix.read(folder / "manifest.json")["files"]["runs.csv"]:
            raise ValueError(f"Frozen reference changed: {ref}")
        with patch.object(formal, "NATIVE", METHODS):
            tasks, _ = formal.grid(grid)
        with ref.open(encoding="utf8") as source:
            for row in csv.DictReader(source):
                if row["method"] in METHODS:
                    key = row["record"]
                    task = tasks.pop(key)
                    if task[0]["method"] != row["method"] or key in plan:
                        raise ValueError(key)
                    plan[key] = (task, dict(grid=grid, **row))
        if tasks:
            raise ValueError(f"Missing references: {len(tasks)}")
    return plan


def report(plan, results, folder):
    rows, totals = [], {}
    for key, (_, original) in plan.items():
        record = {k: original[k] for k in ("grid", "dataset", "pack", "n", "condition", "method", "record")}
        row = results[key]
        if any(int(original[k]) != row[k] for k in CHECK):
            raise ValueError(f"Difference from frozen run: {original} {row}")
        rows.append({**record, **row})
        totals.setdefault((record["grid"], record["method"]), Counter()).update(row)
    summary = [dict(grid=g, method=m, **v) for (g, m), v in totals.items()]
    for name, values in [("runs", rows), ("summary", summary)]:
        e.cpu.write_csv(folder / (name + ".csv"), values)
    matrix.dump(
        folder / "manifest.json",
        dict(
            script_sha256=e.sha(Path(__file__)),
            grids=GRIDS,
            rows=len(rows),
            matched=CHECK,
            inputs={g: e.sha(e.LAB / "results" / ("formal-" + g) / t / "runs.csv") for g, t in GRIDS.items()},
            files={n: e.sha(folder / n) for n in ("runs.csv", "summary.csv")},
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    plan = inputs()
    version = e.sha(Path(__file__))
    output = OUT / e.digest([version, list(plan)])[:12]
    cache = output / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    results = {}
    missing = []
    for key in plan:
        path = cache / (key + ".json")
        if path.exists():
            entry = matrix.read(path)
            if e.digest([key, entry["row"]]) != entry["digest"]:
                raise ValueError(f"Invalid cached observation: {path}")
            results[key] = entry["row"]
        else:
            missing.append(key)
    print(f"{output}  cached {len(results)} / {len(plan)}", flush=True)
    missing.sort(key=lambda k: int(plan[k][1]["n"]) * int(plan[k][1]["read_pages"]), reverse=True)
    if missing:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            pending = {pool.submit(audit, plan[k][0]): k for k in missing}
            for future in as_completed(pending):
                key = pending[future]
                try:
                    row = future.result()
                    if any(int(plan[key][1][k]) != row[k] for k in CHECK):
                        raise ValueError(f"Mismatch with frozen result for {key}: {row}")
                except Exception:
                    for other in pending:
                        other.cancel()
                    print(key, plan[key][1]["method"], flush=True)
                    raise
                matrix.dump(cache / (key + ".json"), dict(row=row, digest=e.digest([key, row])))
                results[key] = row
                if len(results) % 100 == 0:
                    print(len(results), "/", len(plan), flush=True)
    if version != e.sha(Path(__file__)):
        raise ValueError("Audit script changed during replay")
    report(plan, results, output)
    print(f"Verified all {len(results)} paired rows", flush=True)


if __name__ == "__main__":
    main()
