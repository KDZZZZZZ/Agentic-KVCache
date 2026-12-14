"""Read the four P3b waves. Align times to each barrier and compare matched sessions."""

from bisect import bisect_right
from collections import Counter
import csv
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from verify_p3 import HERE, LAB, Baseline, activate, candidate, read_result, sha
from ttft_audit import recover
from p3_v1.runner import require
from p3_v1.scale import INPUTS, result_path, setup, validate

RF, CUT = "Rank-Frontier", "RF-Cut"
OUT = HERE / "results"


def source(base, size, name, reference=None):
    key, _, group = setup(base, "b", size, name)
    root = result_path(key)
    release = LAB / "p3_v1/results" / ("scale-v1" if name == RF else "scale-v1-rf-cut")
    lock = json.loads((release / "manifest.json").read_bytes())
    entry = lock["results"][f"b/{size}/{name}/result.json"]
    require(lock["parent"] == base.lock and key == entry["identity"]
            and sha(root / "result.json") == entry["sha256"], "changed wave")
    metrics = read_result(root, key)
    validate(key, metrics, reference)
    log, = [root / f for f in entry["raw"] if f.endswith("/events.jsonl.gz")]
    return log, group, metrics


def client(log, group, metrics):
    data = json.loads(log.with_name("requests.json").read_bytes())
    waits, gaps = recover(data, group["size"], metrics["outputs"], metrics["first_us"])
    anchor = data["barrier"]["anchor"]
    rows = {}
    for r in data["replies"]:
        _, key, turn = r["rid"].split("-")
        rows[key, int(turn)] = {k: r[k] - anchor for k in ("due", "sent", "first", "finished")}
    totals: Counter[str] = Counter()
    for i, session in enumerate(group["sessions"]):
        key = session["key"]
        initial = rows[key, 0]
        last = rows[key, 6]["finished"]
        ttft = gap = tail = 0
        for turn in range(1, 7):
            row = rows[key, turn]
            require(gaps[i, turn] == session["gaps"][turn - 1], "unexpected tool interval")
            gap += gaps[i, turn]
            ttft += waits[i, turn]
            tail += row["finished"] - row["first"]
        require(last == initial["finished"] + gap + ttft + tail, "session does not balance")
        totals.update(initial_first_us=initial["first"], initial_finished_us=initial["finished"],
                      final_finished_us=last, tool_us=gap, restore_tail_us=tail, ttft_us=ttft)
    return rows, totals


def split_ready(due, ready, reads):
    """Attribute only a GET that actually overlaps the return-to-ready interval."""
    require(ready >= due, "premature ready")
    post = [x for x in reads if x["wall_us"] >= due]
    require(len(post) <= 1, "multiple post-return publications require a different decomposition")
    if not post:
        return 0, 0, 0, ready - due
    x = post[0]
    start, end, published = x["get_start_us"], x["get_end_us"], x["wall_us"]
    require(start <= end <= published <= ready, "invalid read timeline")
    return max(0, start - due), max(0, end - max(start, due)), ready - max(end, due), 0


def account_blocking(requests, snap, issued, publication, stats):
    # Count time on the single lane only while another returned request
    # is observed missing. No assumption about the legality of a different choice.
    start = publication["get_start_us"]
    end = publication["wall_us"]
    require(snap.version == issued["version"] and issued["at"] <= start, "wrong issue epoch")
    for r in snap.pending:
        if r.key == issued["key"] or r.ready or r.due > issued["at"]:
            continue
        victim = requests[r.key, r.turn]
        require(victim.get("blocked_until", 0) <= start, "overlapping lane intervals")
        victim["blocked_until"] = end
        kind = "shorter" if issued["count"] < r.pages - r.host else "equal_or_larger"
        stats[kind + "_pairs"] += 1
        stats[kind + "_us"] += end - start
        if kind == "shorter" and issued["due"] > r.due:
            stats["later_shorter_us"] += end - start


def scan(log, rows, stats, metrics):
    from unified.core.events import events
    from unified.core.state import Snapshot

    plans: list[tuple] = []
    commits, reads = [], []
    snapshot = ticket = None
    prev = 0
    for e in events(log):
        at, wall, event = e["at"], e["wall_us"], e["kind"]
        require(prev <= wall and at <= wall, "nonmonotone receipt clock")
        prev = wall
        stats["events"] += 1
        if event == "decision":
            snapshot = Snapshot.decode(e["snapshot"])
            stats["plans"] += 1
            if len(plans) < 32:
                plans.append((snapshot, e["plan"]))
        elif event == "capacity" and e["commit"] and e["purpose"] == "write" and not e["turn"]:
            if e["feasible"]:
                commits.append((wall, e["target"], e["requested"]))
        elif event == "suspend":
            row = rows[e["key"], e["turn"]]
            require(row["due"] == e["due"], "wrong suspension")
            row.update(pages=e["pages"], reads=[])
        elif event == "issue":
            require(ticket is None and snapshot is not None, "unexpected issue")
            ticket = (snapshot, e)
        elif event == "publish":
            if ticket is None:
                raise ValueError("publish without issue")
            state, issue = ticket
            require(issue["ticket"] == e["ticket"] and issue["key"] == e["key"], "wrong ticket")
            row = rows[e["key"], issue["turn"]]
            row["reads"].append(e)
            reads.append((e["get_start_us"], issue))
            account_blocking(rows, state, issue, e, stats)
            stats["past_due_at_get"] += issue["at"] < issue["due"] <= e["get_start_us"]
            ticket = None
        elif event == "ready":
            rows[e["key"], e["turn"]].setdefault("ready", wall)
        elif event == "admit":
            rows[e["key"], e["turn"]]["admit"] = at
    require(ticket is None and stats["plans"] == metrics["decisions"]
            and sum(r["count"] for _, r in reads) == metrics["read_pages"], "incomplete events")
    require(len(commits) == len({k for _, k, _ in commits}) == metrics["n"] // 6,
            "missing initial write commits")
    return plans, commits, reads


def summarize(rows, stats, metrics):
    by_pages: Counter[int] = Counter()
    for (key, turn), row in rows.items():
        if not turn:
            continue
        due, ready = row["due"], row["ready"]
        pre, own, publish, hot = split_ready(due, ready, row["reads"])
        require(row.get("blocked_until", 0) <= due + pre, f"invalid blocking for {key}/{turn}")
        require(due <= ready <= row["admit"] <= row["first"], "bad recovery timing")
        stats.update(before_get_us=pre, own_get_us=own, publication_us=publish,
                     no_overlapping_read_us=hot, ready_to_admit_us=row["admit"] - ready,
                     admit_to_first_us=row["first"] - row["admit"], waited_for_get=int(pre > 0))
        row["before"] = pre
        by_pages[row["pages"]] += pre
    require(stats["before_get_us"] + stats["own_get_us"] + stats["publication_us"]
            + stats["no_overlapping_read_us"] == metrics["ready_us"]
            and metrics["ready_us"] + stats["ready_to_admit_us"] == metrics["admission_us"]
            and metrics["admission_us"] + stats["admit_to_first_us"] == stats["ttft_us"],
            "TTFT does not balance")
    stats["other_before_get_us"] = stats["before_get_us"] - stats["shorter_us"] - stats["equal_or_larger_us"]
    require(stats["other_before_get_us"] >= 0 and sum(by_pages.values()) == stats["before_get_us"],
            "double counted lane occupancy")
    for lo, hi in ((4, 8), (9, 12), (13, 15), (16, 16)):
        stats[f"before_get_{lo}_{hi}_us"] = sum(by_pages[p] for p in range(lo, hi + 1))


def timeline(rows, commits, reads):
    initial = [r for (_, t), r in rows.items() if not t]
    restores = [r for (_, t), r in rows.items() if t]
    queue = [r for r in restores if r["before"] > 0]
    series = dict(initial_commits=[x[0] for x in commits], initial_done=[r["finished"] for r in initial],
                  restore_due=[r["due"] for r in restores], restore_first=[r["first"] for r in restores],
                  queued=[r["due"] for r in queue], served=[r["due"] + r["before"] for r in queue],
                  gets=[x[0] for x in reads])
    for values in series.values():
        values.sort()
    last = max(r["finished"] for r in restores)
    for seconds in range(0, last // 1_000_000 + 11, 10):
        tick = seconds * 1_000_000
        counts = {k: bisect_right(v, tick) for k, v in series.items()}
        yield dict(seconds=seconds, **counts, waiting_get=counts["queued"] - counts["served"],
                   waiting_first=counts["restore_due"] - counts["restore_first"])


def first_difference(size, tracked):
    """Swap the one differing floor, including its lock or relative due time."""
    from unified.policies.lab import project
    from unified.policies.registry import policy

    plans, _, reads = tracked[RF]
    others, _, other_reads = tracked[CUT]
    pos = next(i for i, (a, b) in enumerate(zip(plans, others)) if a[1] != b[1])
    fields = ("key", "turn", "start", "count", "demand")
    issue = next(i for i, ((_, a), (_, b)) in enumerate(zip(reads, other_reads))
                 if any(a[k] != b[k] for k in fields))
    methods = [policy(candidate(name)[0]) for name in (RF, CUT)]
    for name, opposite in ((RF, CUT), (CUT, RF)):
        original, commits, issued = tracked[name]
        state, plan = original[pos]
        alt, target = tracked[opposite][0][pos]
        floors, other = dict(state.host_floors), dict(alt.host_floors)
        key, = [k for k in floors.keys() | other.keys() if floors.get(k) != other.get(k)]
        r, = [r for r in state.requests if r.key == key]
        peer, = [r for r in alt.requests if r.key == key]
        require(r.host == peer.host and r.pages == peer.pages and r.turn == peer.turn,
                "different physical prefixes")
        if r.host_locked != peer.host_locked:
            cause = "host_lock"
            changed = replace(r, host_locked=peer.host_locked)
            host = replace(state.host, locked=state.host.locked + peer.host_locked - r.host_locked)
        else:
            cause = "due_crossing"
            require(state.returned(r) != alt.returned(peer), "same return status")
            changed = replace(r, due=state.now + peer.due - alt.now)
            host = state.host
        swapped = replace(state, host=host, host_floors=alt.host_floors,
                          requests=tuple(changed if item.key == key else item for item in state.requests))
        for method in methods:
            require(method.decide(state).encode() == plan and method.decide(swapped).encode() == target,
                    "first differing plan not reproduced")
        t, read = issued[issue]
        yield dict(size=size, policy=name, initial_commit_us=commits[0][0], first_plan_us=original[0][0].now,
                   different_plan=state.version, plan_at_us=state.now, changed_key=key, cause=cause,
                   due_minus_now_us=r.due-state.now, host_locked=r.host_locked, floor=floors.get(key, 0),
                   projected_capacity=project(state)[2], other_plan_reproduced=True,
                   different_ticket=read["ticket"], issue_at_us=read["at"], get_start_us=t,
                   read_key=read["key"], turn=read["turn"], pages=read["count"], demand=read["demand"])


def main():
    base = Baseline()
    series: list[dict] = []
    summary, differences = [], []
    with TemporaryDirectory() as tmp:
        activate(base, "b", Path(tmp))
        for size in INPUTS:
            tracked = {}
            reference = None
            for name in (RF, CUT):
                log, group, metrics = source(base, size, name, reference)
                reference = metrics
                rows, stats = client(log, group, metrics)
                tracked[name] = scan(log, rows, stats, metrics)
                summarize(rows, stats, metrics)
                summary.append(dict(size=size, policy=name, **stats, raw_sha256=sha(log)))
                series.extend(dict(size=size, policy=name, **t) for t in timeline(rows, *tracked[name][1:]))
                print(size, name, stats["plans"], "decisions,", stats["before_get_us"], "us before GET", flush=True)
            differences.extend(first_difference(size, tracked))
    for suffix, report in (("accounting", summary), ("timeline", series), ("divergence", differences)):
        with (OUT / f"p3b_{suffix}.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=report[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(report)


if __name__ == "__main__":
    main()
