"""Aggregate audited recovery waits by reusable prefix length.

Clip all intervals to [0, window) in barrier-relative microseconds. Count a GET
as speculative by its issue flag. A read can pass several waiting turns.
"""
import argparse
from bisect import bisect_left
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

from .chain import Turn, client_turns
from .metrics import require
from unified.core.events import events
from unified.core.state import Snapshot
from unified.protocols.baseline import engine

BANDS = ("4-8", "9-12", "13-15", "16")
METRICS = ("ready_us", "stable_ready_us", "admission_us", "first_us", "before_last_get_us",
           "other_reads", "other_prefetches", "feasible_reads", "feasible_shorter", "feasible_prefetches")


def _feasible(snapshot, issue, counts):
    # Only current, physically movable suffixes. Exclude the target's own
    # pages and unassigned old branches. Policy pins may be shortened.
    s = Snapshot.decode(snapshot)
    if s.host_floors is None:
        raise ValueError("physical floors unavailable")
    floors = dict(s.host_floors)
    movable = {r.key: max(0, r.host - max(r.gpu, floors.get(r.key, 0))) for r in s.requests}
    available = s.host.free + sum(movable.values())
    for r in s.pending:
        if r.key == issue["key"] or not s.returned(r) or r.ready:
            continue
        need = min(s.batch, r.pages - r.host)
        if need <= available - movable[r.key]:
            c = counts[r.key, r.turn]
            c[0] += 1
            c[1] += issue["count"] < need
            c[2] += not issue["demand"]


def recoveries(rows, calls, window=None):
    first: dict[Turn, int] = {}
    stable, admitted = {}, {}
    starts: list[int] = []
    hints: list[int] = []
    own: dict[Turn, list[int]] = defaultdict(list)
    own_hints: dict[Turn, list[int]] = defaultdict(list)
    counts: dict[Turn, list[int]] = defaultdict(lambda: [0, 0, 0])
    at_last = {}
    snapshot = ticket = None
    for e in rows:
        kind = e["kind"]
        if kind == "decision":
            snapshot = e["snapshot"]
        elif kind == "issue":
            require(snapshot is not None and ticket is None, "unexpected read")
            ticket = e, snapshot
        elif kind == "publish":
            if ticket is None:
                raise ValueError("unmatched GET")
            issue, state = ticket
            ticket = None
            k, t = (issue["key"], issue["turn"]), e["get_start_us"]
            require(k in calls and (issue["key"], issue["ticket"]) == (e["key"], e["ticket"])
                    and (not starts or starts[-1] <= t), "incorrect GET")
            at_last[k] = counts[k].copy()
            starts.append(t)
            own[k].append(t)
            if not issue["demand"]:
                hints.append(t)
                own_hints[k].append(t)
            if window is None or t < window:
                _feasible(state, issue, counts)
        elif kind in ("ready", "admit"):
            k = e["key"], e["turn"]
            require(k in calls and k not in admitted, "unknown or completed turn")
            if kind == "ready":
                first.setdefault(k, e["wall_us"])
                stable[k] = e["wall_us"]
            else:
                admitted[k] = e["at"]
    require(ticket is None and first.keys() == admitted.keys() == calls.keys(), "incomplete receipts")
    for k, c in calls.items():
        require(0 <= c.due <= first[k] <= stable[k] <= admitted[k] <= c.first, "invalid timing")
        if window is not None and c.due >= window:
            continue
        stop = min(c.first, window) if window is not None else c.first
        last = own[k][-1] if own[k] else 0
        require(last <= stable[k], "read after readiness")
        end = max(c.due, min(last, stop))

        def count(times):
            return bisect_left(times, end) - bisect_left(times, c.due)

        times = [min(t, stop) - c.due for t in (first[k], stable[k], admitted[k], c.first)]
        values = [*times, end - c.due, count(starts) - count(own[k]), count(hints) - count(own_hints[k]),
                  *at_last.get(k, (0, 0, 0))]
        yield k, dict(zip(METRICS, values, strict=True))


def grouped(rows, calls, window=None):
    groups: list[dict] = [dict(pages=band, n=0, **dict.fromkeys(METRICS, 0)) for band in BANDS]
    for k, metrics in recoveries(rows, calls, window):
        pages = calls[k].pages
        require(4 <= pages <= 16, "unsupported page count")
        group = groups[bisect_left((8, 12, 15, 16), pages)]
        group["n"] += 1
        for name, value in metrics.items():
            group[name] += value
    return groups


def inspect(path, window=None):
    def read(name):
        return json.loads((path / f"{name}.json").read_text())

    record = read("finished")
    fp, group = record["fingerprint"], read("owner")["group"]
    require(engine.digest(fp) == path.parent.name and engine.digest(group) == fp["input"], "changed identity")
    for name, digest in record["files"].items():
        require(engine.sha(path / name) == digest, "changed " + name)
    calls = client_turns(group, read("requests"), read("barrier"))
    result = grouped(events(path / "events.jsonl.gz"), calls, window)
    audit = read("audit")["cohorts"]["all"]
    if window is None:
        for name in ("n", "ready_us", "stable_ready_us", "admission_us", "first_us"):
            require(sum(r[name] for r in result) == audit[name], "audit mismatch: " + name)
    info = {k: fp["spec"][k] for k in ("pack", "size", "tier", "repeat", "policy")}
    return [dict(run=path.parent.name, **info, window_us=window, **r) for r in result]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempts", nargs="+", type=Path)
    parser.add_argument("--seconds", type=int, help="clip intervals at this many seconds from the barrier")
    args = parser.parse_args()
    if args.seconds is not None and args.seconds <= 0:
        parser.error("expected positive window")
    data = [r for p in args.attempts for r in inspect(p, args.seconds * 1_000_000 if args.seconds else None)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
