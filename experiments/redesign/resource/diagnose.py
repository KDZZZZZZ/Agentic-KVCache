"""Audit tight P3a runs and replay shared ordinal service times in memory.

All differences are Ours minus A. A shared tape assigns the same latency to the
nth page read, irrespective of address. Its range and symmetric decomposition
are sensitivity checks, not independent measurements or causal estimates.
Event overlaps use logical read_start/read_complete, which can include planner
time. In the wall-clock counters, delivery includes checksum and handoff.
"""
import argparse
import csv
import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from itertools import groupby
from math import inf
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "kv-replay" / "kv_experiments"))
sys.path.insert(0, str(HERE.parents[1] / "frozen-v1"))
import prefix_solver  # noqa: E402
import simulator  # noqa: E402
from simulator import Turn, simulate, warm  # noqa: E402

PAIR = ("A", "Ours")
TIMES = ("queue_us", "get_us", "delivery_us", "effective_us")
PARTS = ("own_read_us", "other_read_us", "no_read_us")


class TapeDriver:
    """One channel, integer-microsecond clock, uniform time within each batch."""

    def __init__(self, batches, anchor):
        self.tape = [b["effective_us"] / b["pages"] for b in batches for _ in range(b["pages"])]
        self.anchor = anchor
        self.cursor = self.now = 0
        self.finish = inf

    def setup(self, hot):
        pass

    def trim(self, i, length):
        pass

    def start(self, i, offset, k):
        assert self.finish == inf
        pages = self.tape[self.cursor:self.cursor + k]
        self.finish = self.now + round(sum(pages) + (k - len(pages)) * self.anchor)
        self.cursor += k

    def advance(self, t):
        self.now = min(t, self.finish)
        assert self.now < inf
        return self.now

    def ready(self):
        return self.now >= self.finish

    def complete(self):
        self.finish = inf


def audit(row, traces, initial):
    """Rebuild the private prefixes, then intersect each wait with the single lane."""
    hot = initial.copy()
    batches = row["delivery_batches"]
    counts = Counter()
    reads, resumes = {}, {}
    active = None
    previous = 0
    for event in row["events"]:
        i, at, kind = event["i"], event["at"], event["event"]
        assert at >= previous and event["turn"] == 0
        previous = at
        if kind == "evict":
            hot[i] -= event["pages"]
            assert hot[i] >= 0
        elif kind == "release":
            assert hot[i] == event["pages"]
            hot[i] = 0
        elif kind == "read_start":
            assert active is None
            active = (i, hot[i], event["pages"], at)
        elif kind == "read_complete":
            owner, offset, pages, start = active
            b = batches[len(reads)]
            assert (owner, offset, pages) == (i, hot[i], event["pages"])
            assert pages == b["pages"] and 0 < pages <= 16
            assert abs(b["effective_us"] - sum(b[k] for k in TIMES[:3])) < .01
            address = i, offset, pages
            counts[address] += 1
            reads[(*address, counts[address])] = dict(index=len(reads), start_us=start, end_us=at,
                                                       get_us=b["get_us"], effective_us=b["effective_us"])
            hot[i] += pages
            active = None
        elif kind == "resume":
            assert i not in resumes and event["due"] == traces[i][0].gap <= at
            assert hot[i] == traces[i][0].pages == event["resident"]
            resumes[i] = (event["due"], at)
    assert active is None and len(reads) == len(batches) and not any(hot)
    assert len(resumes) == row["recoveries"] == len(traces)
    assert sum(b["pages"] for b in batches) == row["read_pages"]
    waits = []
    for i, (due, at) in sorted(resumes.items()):
        own = other = 0
        for (owner, *_), read in reads.items():
            overlap = max(0, min(at, read["end_us"]) - max(due, read["start_us"]))
            if owner == i:
                own += overlap
            else:
                other += overlap
        assert own + other <= at - due
        waits.append(dict(i=i, due_us=due, resume_us=at, wait_us=at-due,
                          own_read_us=own, other_read_us=other, no_read_us=at-due-own-other))
    assert sum(w["wait_us"] for w in waits) == row["J_us"]
    for read in reads.values():
        read["full_waiters"] = sum(due <= read["start_us"] and read["end_us"] <= at
                                   for due, at in resumes.values())
    return waits, reads


def crossover(row, replay):
    """Replay each observed delivery sequence with both policies and its source."""
    source = row["policy"]
    out = dict(source_policy=source, measured_J_us=row["J_us"], source_pages=row["read_pages"])
    results = {p: replay(p, row["delivery_batches"]) for p in dict.fromkeys((*PAIR, source))}
    for label, p in (("A", "A"), ("Ours", "Ours"), ("self", source)):
        pages = results[p]["read_pages"]
        out[label + "_J_us"] = results[p]["J_us"]
        out[label + "_pages"] = pages
        out[label + "_padded_pages"] = max(0, pages - row["read_pages"])
    out["delta_us"] = out["Ours_J_us"] - out["A_J_us"]
    out["self_error_us"] = out["self_J_us"] - row["J_us"]
    # Include loop, planning and wake-up time as a separate sensitivity check.
    # A few milliseconds can cross a deadline and change the next batch.
    starts = [e for e in row["events"] if e["event"] == "read_start"]
    ends = [e for e in row["events"] if e["event"] == "read_complete"]
    wall = [dict(pages=a["pages"], effective_us=b["at"]-a["at"]) for a, b in zip(starts, ends)]
    with_overhead = {p: replay(p, wall)["J_us"] for p in results}
    out["wall_delta_us"] = with_overhead["Ours"] - with_overhead["A"]
    out["wall_self_error_us"] = with_overhead[source] - row["J_us"]
    return out


def mechanism(key, source, batches, replay, policies):
    """Keep planning inputs fixed. Change only the execution batch limit."""
    observed = sum(b["pages"] for b in batches) if batches is not None else None
    for batch in (16, 8, 4, 1):
        ours = replay("Ours", batches, batch)
        for policy in policies:
            if batch != 16 and policy not in ("Ours", "CacheWise", "A"):
                continue
            result = ours if policy == "Ours" else replay(policy, batches, batch)
            events = result["events"]
            starts = (e for e in events if e["event"] == "read_start")
            groups = [(i, sum(e["pages"] for e in chunk))
                      for i, chunk in groupby(starts, key=lambda e: e["i"])]
            evictions = [(e["at"], e["i"], e["pages"]) for e in events if e["event"] == "evict"]
            waits = {e["i"]: e["at"]-e["due"] for e in events if e["event"] == "resume"}
            yield dict(**key, source_policy=source, batch=batch, policy=policy, J_us=result["J_us"],
                       Ours_minus_policy_us=ours["J_us"]-result["J_us"],
                       same_events_as_Ours=events == ours["events"],
                       read_pages=result["read_pages"], overridden_pages=result["overridden_pages"],
                       padded_pages=max(0, result["read_pages"]-observed) if observed is not None else 0,
                       read_groups=json.dumps(groups), eviction_time_session_pages=json.dumps(evictions),
                       wait_by_session_us=json.dumps(waits, sort_keys=True))


def summarize(rows, cross, waits, reads):
    a, ours = (cross[p] for p in PAIR)
    measured = rows["Ours"]["J_us"] - rows["A"]["J_us"]
    # Average the two paths through the policy x service-time table.
    policy = (a["delta_us"] + ours["delta_us"]) / 2
    timing = sum(ours[p + "_J_us"] - a[p + "_J_us"] for p in PAIR) / 2
    deltas = [x["delta_us"] for x in cross.values()]
    out = dict(measured_delta_us=measured, shared_min_delta_us=min(deltas),
               shared_max_delta_us=max(deltas), tapes=len(deltas), policy_effect_us=policy,
               timing_effect_us=timing, residual_us=measured-policy-timing)
    for p in PAIR:
        row = rows[p]
        batches = row["delivery_batches"]
        fields = ("J_us", "des_J_us", "read_pages", "des_read_pages", "evicted_pages",
                  "capacity_refusals", "process_read_bytes")
        stats = {k: row[k] for k in fields}
        stats.update(position=row.get("position", list(rows).index(p)), batches=len(batches),
                     plan_us=round(row["plan_cpu_ms"] * 1000, 3))
        stats.update({k: round(sum(b[k] for b in batches), 3) for k in TIMES})
        stats.update({k: sum(w[k] for w in waits[p]) for k in PARTS})
        lane = sum(b["end_us"] - b["start_us"] for b in reads[p].values())
        stats["lane_minus_effective_us"] = round(lane - stats["effective_us"], 3)
        out.update({p + "_" + k: v for k, v in stats.items()})
    return out


def diagnose(root, workload, original_only):
    manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
    for source in (prefix_solver, simulator):
        path = Path(source.__file__)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["source_sha256"][path.name]
    assert hashlib.sha256(workload.read_bytes()).hexdigest() == manifest["workload_sha256"]
    with gzip.open(workload, "rt", encoding="utf-8") as f:
        sets = json.load(f)["sets"]
    cap, anchor = manifest["capacities"]["tight"], manifest["anchor_page_us"]
    assert anchor == 8796
    dest = root / "diagnostic"
    inputs = {"original": (root / "runs.jsonl", manifest["config_hash"])}
    if not original_only and (dest / "runs.jsonl").exists():
        design = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
        assert design["original"] == manifest["config_hash"]
        inputs["diagnostic"] = (dest / "runs.jsonl", design["config_hash"])
    groups = defaultdict(dict)
    for dataset, (path, config_hash) in inputs.items():
        for row in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
            if row["tier"] != "tight":
                continue
            assert row["config_hash"] == config_hash
            group = groups[dataset, row["pack"], row["repeat"]]
            assert row["policy"] not in group and row["status"] == "complete"
            group[row["policy"]] = row

    tables = {name: [] for name in ("waits", "crossover", "pairs", "same_address", "mechanism")}
    for (dataset, pack, repeat), rows in groups.items():
        assert all(p in rows for p in PAIR), (dataset, pack, repeat, "incomplete pair")
        key = dict(dataset=dataset, pack=pack, repeat=repeat)
        sessions = sets[pack][:12]
        turns = [s["records"][3] for s in sessions]
        sizes = [t["n_pages"] for t in turns]
        traces = [[Turn(t["n_pages"], t["gap_us"], t["u_hat_us"], t["use_us"])] for t in turns]
        initial = warm(sizes, cap)

        def replay(policy, batches=None, batch=16):
            driver = None if batches is None else TapeDriver(batches, anchor)
            return simulate(traces, cap, anchor, policy, batch=batch, mode="soft", initial=initial,
                            profile="paired", actions=True, driver=driver)

        policies = groups["original", pack, 0]
        if dataset == "original":
            tables["mechanism"].extend(mechanism(key, "flat", None, replay, policies))
        waits, reads, cross = {}, {}, {}
        for p, row in rows.items():
            assert (row["agents"], row["transition_index"], row["capacity"], row["page_us"]) == (12, 3, cap, anchor)
            assert row["session_ids"] == [s["session_id"] for s in sessions]
            flat = replay(p)
            assert flat["J_us"] == row["des_J_us"] and flat["read_pages"] == row["des_read_pages"], (key, p)
            waits[p], reads[p] = audit(row, traces, initial)
            tables["waits"].extend(dict(**key, policy=p, **w) for w in waits[p])
            cross[p] = crossover(row, replay)
            tables["crossover"].append(dict(**key, **cross[p]))
            tables["mechanism"].extend(mechanism(key, p, row["delivery_batches"], replay, policies))
        shared = reads["A"].keys() & reads["Ours"].keys()
        for address in sorted(shared):
            i, offset, pages, occurrence = address
            match = dict(**key, i=i, offset=offset, file_page=sum(sizes[:i])+offset,
                         pages=pages, occurrence=occurrence)
            for p in PAIR:
                match.update({p + "_" + k: v for k, v in reads[p][address].items()})
            match["delta_get_us"] = round(match["Ours_get_us"] - match["A_get_us"], 3)
            tables["same_address"].append(match)
        summary = summarize(rows, cross, waits, reads)
        tables["pairs"].append(dict(**key, order=rows["A"].get("order", list(rows)),
                                    matched_batches=len(shared), **summary))

    dest.mkdir(exist_ok=True)
    for name, records in tables.items():
        with (dest / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
    print({name: len(records) for name, records in tables.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "results")
    parser.add_argument("--workload", type=Path, default=HERE.parent / "data/lmcache.json.gz")
    parser.add_argument("--original-only", action="store_true", help="ignore additional diagnostic runs")
    args = parser.parse_args()
    diagnose(args.root, args.workload, args.original_only)
