"""Read-only replay of the three archived test1/256/tight Ours runs.

This is a page-level feasibility bound. Legacy snapshots do not identify
overlapping native locks or branch/split restrictions. No real pool is touched.
"""
import argparse
from collections import Counter
import csv
from itertools import groupby
import json
from pathlib import Path
import sys

from unified.audit.metrics import require
from unified.core.events import events
from unified.core.state import Snapshot
from unified.executor.capacity import Candidate, select_victims
from unified.protocols.baseline import HERE, engine

FIELDS = ("pressure", "same_tick", "gap_pages", "denied_pages", "actual_protected",
          "ready_events", "ready_requests", "ready_pages", "model_feasible", "model_no_relief", "model_protected")


def propose(s, plan, target, gap):
    """Use only information available before the pressure epoch's first receipt."""
    prior = {h.key: h.count for h in s.reservations if h.kind == "retention"}
    pending = {r.key: r for r in s.pending}
    idle = sorted((r for r in s.requests if r.phase == "idle"), key=lambda r: (r.touched, r.key))
    candidates = []
    for r in [*idle, *(pending[k] for k in plan["eviction_priority"])]:
        if r.key == target or (r.phase == "waiting" and s.returned(r) and r.ready):
            continue
        # Assume a lock ending exactly at the old retention cut can be repinned.
        native = 0 if prior.get(r.key) == r.host_locked else r.host_locked
        floor = max(native, r.gpu)
        if r.host > floor:
            candidates.append(Candidate(r.key, r.host, floor, plan["retention"].get(r.key, 0)))
    return select_victims(candidates, gap, True)


def replay(rows):
    result: Counter[str] = Counter()
    prev = None
    for _, epoch in groupby(rows, key=lambda e: e["version"]):
        d = next(epoch)
        if d["kind"] != "decision" or "demand_pressure" not in d["reasons"]:
            prev = d
            for e in epoch:
                prev = e
            continue
        result["pressure"] += 1
        if (prev is None or prev["kind"] != "defer" or prev["reason"] != "capacity"
                or prev["at"] != d["at"]):
            raise ValueError("missing original demand")
        s = Snapshot.decode(d["snapshot"])
        target, gap = prev["key"], prev["needed"] - s.host.free
        require(prev["free"] == s.host.free and gap > 0 and not s.inflight_reads, "bad deficit")
        cuts = propose(s, d["plan"], target, gap)

        # Only the outcome filter and observed accounting may inspect later events.
        receipts = list(epoch)
        prev = receipts[-1] if receipts else d
        issue = next((e for e in receipts if e["kind"] == "issue"), None)
        if not issue or not issue["demand"] or issue["at"] != s.now or issue["key"] != target:
            continue
        require(issue["count"] - s.host.free == gap, "extent changed")
        result["same_tick"] += 1
        result["gap_pages"] += gap
        denied = {e["key"]: e["wanted"] - e["accepted"] for e in receipts
                  if e["kind"] == "retention" and e["reason"] == "progress"}
        ready = [denied[r.key] for r in s.pending if r.key in denied and s.returned(r) and r.ready]
        result["denied_pages"] += sum(denied.values())
        result["ready_events"] += bool(ready)
        result["ready_requests"] += len(ready)
        result["ready_pages"] += sum(ready)
        for e in receipts:
            if e["kind"] == "issue":
                break
            if e["kind"] == "evict" and e["tier"] == "host" and e["target"] == target:
                end = e["before"]
                result["actual_protected"] += max(0, min(end, denied.get(e["key"], 0)) - (end - e["count"]))
        if cuts is not None:
            require(sum(c.end - c.keep for c in cuts) == gap, "model over/under reclaim")
            result["model_feasible"] += 1
            keep = d["plan"]["retention"]
            waived = sum(max(0, min(c.end, keep.get(c.key, 0)) - c.keep) for c in cuts)
            result["model_no_relief"] += not waived
            result["model_protected"] += waived
    return result


def report(root):
    runs: dict = {}
    for audit in root.glob("*/attempt-*/audit.json"):
        record = json.loads((audit.parent / "finished.json").read_text())
        fp = record["fingerprint"]
        spec = fp["spec"]
        if (spec["pack"], spec["size"], spec.get("tier"), spec["policy"]) != ("test1", 256, "tight", "Ours"):
            continue
        require((spec["backend"], spec["admission"], spec["max_running"]) == ("sglang", "ready", 16),
                "wrong execution protocol")
        log = audit.parent / "events.jsonl.gz"
        require(engine.digest(fp) == audit.parent.parent.name and engine.sha(log) == record["files"][log.name],
                "invalid run identity or event hash")
        require(spec["repeat"] not in runs, "duplicate repeat")
        runs[spec["repeat"]] = log
    require(runs.keys() == {0, 1, 2}, "missing repeat")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["repeat", *FIELDS])
    total: Counter[str] = Counter()
    for repeat, log in sorted(runs.items()):
        row = replay(events(log))
        total.update(row)
        writer.writerow([repeat, *(row[k] for k in FIELDS)])
    writer.writerow(["all", *(total[k] for k in FIELDS)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=HERE / "runs/six-ready")
    report(parser.parse_args().root)
