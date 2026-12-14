"""Replay recorded plans on their original snapshots, without rerunning a planner.

Each row covers actual first-minute reads, with no counterfactual state carried
forward. Snapshots give aggregate spare pages but not their branch owners.
Only waiting, previously complete prefixes contribute to the break counts.
"""
import argparse
from collections import Counter
import csv
from itertools import groupby, product
import json
from pathlib import Path
import sys

from .capacity import require
from unified.core.events import events
from unified.core.plan import Plan
from unified.core.state import Snapshot
from unified.executor.capacity import Candidate, Cut, select_victims
from unified.executor.reclamation import ordered_keys
from unified.protocols.baseline import HERE, engine

MODES = ("plan", "lru", "miss-plan", "miss-lru")
FIELDS = ("issued", "changed_target", "no_read", "broken", "broken_16", "trim_pages")


def first_read(s, plan, hinted, mode, respect_order):
    if s.host_floors is None or s.inflight_reads:
        raise ValueError("expected physical floors and an idle lane")
    rows = {r.key: r for r in s.requests}
    floors = dict(s.host_floors)
    idle = sorted((r for r in s.requests if r.phase == "idle" and r.host), key=lambda r: (r.touched, r.key))
    for key in plan.read_order:
        r = rows[key]
        if r.ready or not (s.returned(r) or (key in plan.prefetch and not plan.delays[key]
                                             and (key, r.turn) not in hinted)):
            continue
        count = min(s.batch, r.pages - r.host)
        gap = max(0, count - s.host.free - s.spare_pages)
        waiting = ordered_keys(rows, plan, mode, target=key, respect_order=respect_order)
        candidates = []
        for v in [*idle, *(rows[k] for k in waiting)]:
            floor = max(v.gpu, floors.get(v.key, 0))
            if v.host > floor and not (v.phase == "waiting" and v.ready and s.returned(v)):
                candidates.append(Candidate(v.key, v.host, floor, plan.retention.get(v.key, 0)))
        # Missing-first changes the free suffix order only. The fallback
        # still uses the original ranking of the same permitted candidates.
        protected = None
        if mode.startswith("miss-") and s.returned(r):
            by_key = {v.key: v for v in candidates if v.protected}
            base = ordered_keys(rows, plan, mode.removeprefix("miss-"), target=key, respect_order=respect_order)
            protected = [by_key[k] for k in base if k in by_key]
        cuts = select_victims(candidates, gap, s.returned(r), protected_order=protected)
        if cuts is not None:
            return (key, r.host, count), cuts
    return None, []


def replay(stream, *, observed=None, window=60_000_000):
    """Check one live rule, or compare alternatives on legacy plan snapshots."""
    baseline = observed or ("plan", False)
    rules = (observed,) if observed else product(MODES, (False, True))
    stats: dict[tuple[str, bool], Counter] = {k: Counter() for k in rules}
    hinted: set[tuple[str, int]] = set()
    for _, epoch in groupby(stream, key=lambda e: e["version"]):
        d = next(epoch)
        if window is not None and d["at"] >= window:
            break
        if d["kind"] != "decision":
            continue
        s, plan = Snapshot.decode(d["snapshot"]), Plan(**d["plan"])
        if s.inflight_reads:
            continue
        plan.validate(s)
        rows = {r.key: r for r in s.requests}
        # Freeze predictions before consulting the actual choice or the cut receipts.
        predictions = {key: first_read(s, plan, hinted, *key) for key in stats}
        capacity = None
        released: list[Cut] = []
        for e in epoch:
            if e["kind"] == "capacity" and e["purpose"] != "write" and e["feasible"]:
                capacity, released = e, []
            if capacity and e["kind"] == "evict" and e["tier"] == "host":
                released.append(Cut(e["key"], e["before"], e["before"] - e["count"]))
            if e["kind"] != "issue":
                continue
            actual = e["key"], e["start"], e["count"]
            r = rows[e["key"]]
            require(e["at"] == s.now and e["turn"] == r.turn and e["demand"] == s.returned(r),
                    "issue does not belong to the decision")
            if not capacity or capacity["target"] != r.key:
                raise ValueError("missing grant")
            require(released == [Cut(*c) for c in capacity["cuts"] if not c[0].startswith("@")]
                    and predictions[baseline] == (actual, released), f"v{s.version} read or eviction mismatch")
            for key, (read, cuts) in predictions.items():
                totals = stats[key]
                totals["issued"] += 1
                totals["changed_target"] += read != actual
                totals["no_read"] += read is None
                trimmed = sum(max(0, plan.retention.get(k, 0) - keep) for k, _, keep in cuts)
                if key == baseline:
                    require(trimmed == capacity["protected_gap"], "baseline trim mismatch")
                totals["trim_pages"] += trimmed
                for k, _, _ in cuts:
                    v = rows[k]
                    if v.phase == "waiting" and v.ready:
                        totals["broken"] += 1
                        totals["broken_16"] += v.pages == 16
            if not e["demand"] and e["start"] + e["count"] == r.pages:
                hinted.add((r.key, r.turn))
            break
    return stats


def report(root):
    runs = json.loads((root / "report/manifest.json").read_text())["runs"]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["source", "run", "mode", "respect_order", *FIELDS])
    for name in ("Ours", "MDD"):
        (key, row), = [(k, r) for k, r in runs.items() if r["policy"] == name]
        path = root / key / row["attempt"]
        log = path / "events.jsonl.gz"
        fp = json.loads((path / "finished.json").read_text())["fingerprint"]
        spec = fp["spec"]
        require(engine.digest(fp) == key and engine.sha(log) == row["raw"][log.name], "trace identity mismatch")
        require((spec["policy"], spec["pack"], spec["size"], spec["tier"], spec["max_running"], spec["admission"])
                == (name, "cal", 256, "tight", 16, "ready"), "unexpected calibration")
        for (mode, protected), totals in replay(events(log)).items():
            writer.writerow([name, key, mode, int(protected), *(totals[f] for f in FIELDS)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=HERE / "runs/final-cal")
    report(parser.parse_args().root)
