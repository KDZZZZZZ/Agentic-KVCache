"""First-minute paired snapshot audit. This does not simulate later cache states.

The logs carry native floors and aggregate spare space, not spare leaf owners
or future split success. Compare named-page cuts separately from read receipts.
"""
import argparse
from collections import Counter
import csv
from dataclasses import replace
from itertools import groupby
import json
from pathlib import Path
import sys

from unified.audit.metrics import require
from unified.core.events import events
from unified.core.state import Snapshot
from unified.executor.capacity import Candidate, Cut, select_victims
from unified.policies.lab import project
from .archived_eviction import policy
from unified.protocols.baseline import HERE, engine

FIELDS = ("decisions", "ours_lower", "tied", "mdd_lower", "idle_lane", "different_order",
          "both_read", "same_read", "swap_read_changed", "different_eviction", "swap_matches_mdd",
          "ours_only_pages", "ours_only_16", "mdd_only_pages", "mdd_only_16",
          "issued", "read_verified", "cuts_verified", "spare_issues", "mapping_verified",
          "ordered_differences", "ordered_resolved", "ours_minus_swap", "ours_minus_swap_16",
          "swap_minus_ours", "swap_minus_ours_16")


def score(s, plan):
    rows, jobs, cap = project(s)
    if not jobs:
        return 0
    index = {r.key: i for i, r in enumerate(rows)}
    order = [index[k] for k in plan.read_order if k in index]
    return engine.page.fixed(jobs, cap, order, s.page_us).cost


def first_read(s, plan, hinted):
    """Select from the snapshot and the suspension's earlier prefetch history only."""
    require(s.host_floors is not None and not s.inflight_reads, "expected idle lane and native floors")
    pending = {r.key: r for r in s.pending}
    floors = dict(s.host_floors)
    idle = sorted((r for r in s.requests if r.phase == "idle" and r.host), key=lambda r: (r.touched, r.key))
    victims = []
    for r in [*idle, *(pending[k] for k in plan.eviction_priority)]:
        floor = max(r.gpu, floors.get(r.key, 0))
        if r.host > floor and not (r.phase == "waiting" and s.returned(r) and r.ready):
            victims.append(Candidate(r.key, r.host, floor, plan.retention.get(r.key, 0)))
    for k in plan.read_order:
        r = pending[k]
        if r.ready or not (s.returned(r) or (k in plan.prefetch and not plan.delays[k]
                                             and (k, r.turn) not in hinted)):
            continue
        count = min(s.batch, r.pages - r.host)
        gap = max(0, count - s.host.free - s.spare_pages)
        cuts = select_victims([v for v in victims if v.key != k], gap, s.returned(r))
        if cuts is not None:
            return (k, r.host, count), cuts
    return None, []


def page_set(cuts):
    return {(k, i) for k, end, keep in cuts if not k.startswith("@") for i in range(keep, end)}


def compare_reads(s, plans, hinted, counts):
    (ka, ca), (kb, cb), (ks, cs) = (first_read(s, p, hinted) for p in plans)
    counts["both_read"] += ka is not None and kb is not None
    counts["swap_read_changed"] += ka != ks
    sizes = {r.key: r.pages for r in s.requests}
    left, right, changed = map(page_set, (ca, cb, cs))
    # Direct intervention on all comparable Ours reads, even if MDD chose another target.
    if ka and ka == ks:
        for side, pages in (("ours_minus_swap", left - changed), ("swap_minus_ours", changed - left)):
            counts[side] += len(pages)
            counts[side + "_16"] += sum(sizes[k] == 16 for k, _ in pages)
    if ka and ka == kb:
        counts["same_read"] += 1
        counts["ordered_differences"] += ca != cb
        counts["ordered_resolved"] += ca != cb and ks == kb and cs == cb
        if left != right:
            counts["different_eviction"] += 1
            counts["swap_matches_mdd"] += ks == kb and changed == right
            for side, pages in (("ours", left - right), ("mdd", right - left)):
                counts[side + "_only_pages"] += len(pages)
                counts[side + "_only_16"] += sum(sizes[k] == 16 for k, _ in pages)
    return (ka, ca), (kb, cb)


def replay(rows, name, verify_mapping=False):
    ours, mdd = policy("Ours"), policy("MDD")
    mapped = policy("Ours-MDD-Evict") if verify_mapping else None
    counts: Counter[str] = Counter()
    hinted: set[tuple[str, int]] = set()
    for _, group in groupby(rows, key=lambda e: e["version"]):
        e = next(group)
        if e["at"] >= 60_000_000:
            break
        if e["kind"] != "decision":
            continue
        s = Snapshot.decode(e["snapshot"])
        a, b = ours.decide(s), mdd.decide(s)
        require((a if name == "Ours" else b).encode() == e["plan"], "original plan mismatch")
        swapped = replace(a, eviction_priority=b.eviction_priority)
        if mapped:
            require(mapped.decide(s) == swapped, "mapping changed another plan field")
            counts["mapping_verified"] += 1
        counts["decisions"] += 1
        x, y = score(s, a), score(s, b)
        counts["ours_lower" if x < y else "mdd_lower" if x > y else "tied"] += 1
        if s.inflight_reads:
            continue
        counts["idle_lane"] += 1
        counts["different_order"] += a.read_order != b.read_order
        predictions = compare_reads(s, (a, b, swapped), hinted, counts)
        # Consume receipts only after all three predictions are frozen.
        target, cuts = predictions[0 if name == "Ours" else 1]
        actual = None
        released: list[Cut] = []
        for receipt in group:
            if receipt["kind"] == "capacity" and receipt["purpose"] != "write" and receipt["feasible"]:
                actual = [Cut(*c) for c in receipt["cuts"]]
                released = []
            if actual is not None and receipt["kind"] == "evict" and receipt["tier"] == "host":
                end = receipt["before"]
                released.append(Cut(receipt["key"], end, end - receipt["count"]))
            if receipt["kind"] == "issue":
                if actual is None:
                    raise ValueError("missing capacity receipt")
                require(released == [c for c in actual if not c.key.startswith("@")], "missing eviction")
                k = receipt["key"]
                end = receipt["start"] + receipt["count"]
                if not receipt["demand"] and end == next(r.pages for r in s.requests if r.key == k):
                    hinted.add((k, receipt["turn"]))
                counts["issued"] += 1
                counts["spare_issues"] += any(c.key.startswith("@") for c in actual)
                if target == (k, receipt["start"], receipt["count"]):
                    counts["read_verified"] += 1
                    counts["cuts_verified"] += cuts == released
                break
    return counts


def report(root, verify_mapping=False):
    runs = json.loads((root / "report/manifest.json").read_text())["runs"]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["source", *FIELDS])
    total: Counter[str] = Counter()
    for name in ("Ours", "MDD"):
        (key, row), = [(k, r) for k, r in runs.items() if r["policy"] == name]
        folder = root / key / row["attempt"]
        path = folder / "events.jsonl.gz"
        fp = json.loads((folder / "finished.json").read_text())["fingerprint"]
        spec = fp["spec"]
        require(engine.digest(fp) == key and engine.sha(path) == row["raw"][path.name], "bad trace")
        require((spec["pack"], spec["size"], spec["tier"], spec["policy"], spec["max_running"], spec["admission"])
                == ("cal", 256, "tight", name, 16, "ready"), "wrong calibration pair")
        result = replay(events(path), name, verify_mapping)
        total.update(result)
        writer.writerow([name, *(result[k] for k in FIELDS)])
    writer.writerow(["all", *(total[k] for k in FIELDS)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=HERE / "runs/final-cal")
    p.add_argument("--verify-mapping", action="store_true")
    report(**vars(p.parse_args()))
