"""CSV diagnostics for audited six-turn attempts. All event times are monotonic µs.

Only the prefill counters use server.log. Its [10, 30) s window starts at
the first post-health prefill's logged whole second, not the client barrier.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime
from itertools import accumulate
import json
from pathlib import Path
import re
import sys

from .chain import Turn, client_turns
from .metrics import require
from unified.core.events import events
from unified.core.state import Snapshot
from unified.policies.registry import P1
from unified.protocols.baseline import engine


def _pressure(rows, stats):
    """Attribute rejected page-epochs, and integrate left-held snapshots from the first decision."""
    cap = 40_000_000
    counts: Counter[str] = Counter()
    samples = []
    version, cause, end = None, set(), 0
    for e in rows:
        if e["kind"] == "decision":
            version = e["version"]
            cause = {"write_pressure", "demand_pressure"}.intersection(e["reasons"])
            if e["at"] < cap:
                counts.update(cause)
                s = Snapshot.decode(e["snapshot"])
                free = s.host.free
                missing = sum(s.returned(r) and not r.ready for r in s.pending)
                samples.append((s.now, free, free + s.host.evictable, missing))
        elif e["kind"] == "retention":
            require(version == e["version"], "wrong retention epoch")
            counts["wanted"] += e["wanted"]
            counts["accepted"] += e["accepted"]
            if e["reason"] == "progress":
                require(len(cause) == 1, "ambiguous pressure")
                counts[next(iter(cause)) + "_pages"] += e["wanted"] - e["accepted"]
            elif e["reason"] == "unsafe_split":
                counts["unsafe"] += e["wanted"] - e["accepted"]
        elif e["kind"] == "trim":
            lost = e["before"] - e["keep"]
            require(lost > 0 and e["purpose"] in ("write", "demand"), "invalid trim")
            counts["accepted"] -= lost
            counts[e["purpose"] + "_pressure_pages"] += lost
            counts[e["purpose"] + "_trimmed_pages"] += lost
        else:
            end = e["at"]
            yield e
    require(counts["wanted"] - counts["accepted"] ==
            counts["write_pressure_pages"] + counts["demand_pressure_pages"] + counts["unsafe"],
            "unattributed rejection")
    stats.update(wanted_pages=counts["wanted"], accepted_pages=counts["accepted"],
                 write_trimmed_pages=counts["write_trimmed_pages"],
                 demand_trimmed_pages=counts["demand_trimmed_pages"],
                 write_rejected_pages=counts["write_pressure_pages"],
                 demand_rejected_pages=counts["demand_pressure_pages"],
                 unsafe_split_pages=counts["unsafe"], write_pressure_40s=counts["write_pressure"],
                 demand_pressure_40s=counts["demand_pressure"])
    finish = min(cap, end)
    span = finish - samples[0][0] if samples else 0
    for i, name in enumerate(("mean_free_40s", "mean_free_plus_evictable_40s", "mean_returned_missing_40s"), 1):
        area = sum((b[0] - a[0]) * a[i] for a, b in zip(samples, samples[1:] + [(finish,)]))
        stats[name] = area / span if span > 0 else None


def timing(rows, calls):
    ready: dict[str, Turn] = {}
    first: dict[Turn, int] = {}
    stable, admitted = {}, {}
    awaiting: set[str] = set()
    stats: dict = {}
    ticket = None
    last_get, waits = {}, {}
    peak = early = passed = shifted = 0
    for e in _pressure(rows, stats):
        kind, key = e["kind"], e.get("key")
        if kind == "issue":
            require(ticket is None, "overlapping reads")
            ticket = e
        elif kind == "publish":
            if ticket is None or (key, e["ticket"]) != (ticket["key"], ticket["ticket"]):
                raise ValueError("unmatched GET")
            last_get[key, ticket["turn"]] = e["get_start_us"]
            ticket = None
        if kind == "new_miss":
            ready.pop(key, None)
        if kind not in ("ready", "admit", "batch_entry"):
            continue
        if kind == "batch_entry":
            require(key in awaiting, "missing admission")
            awaiting.remove(key)
            passed += e.get("overtaken_initial", 0) > 0
            shifted += e.get("ready_shift", 0) != 0
            continue
        turn = key, e["turn"]
        require(turn in calls and turn not in admitted, "wrong recovery")
        r = calls[turn]
        if kind == "ready":
            require(key not in ready and key not in awaiting and e["wall_us"] >= r.due, "duplicate or early ready")
            ready[key] = turn
            first.setdefault(turn, e["wall_us"])
            stable[turn] = e["wall_us"]
            # Replace after a new miss. Each [due, final GET start) is charged only once.
            waits[turn] = max(0, last_get.get(turn, 0) - r.due)
            require(waits[turn] <= stable[turn] - r.due, "read after readiness")
            peak = max(peak, len(ready))
        else:
            require(ready.get(key) == turn and max(r.sent, stable[turn]) <= e["at"] <= r.first,
                    "invalid admission")
            del ready[key]
            awaiting.add(key)
            admitted[turn] = e["at"]
            early += max(0, min(e["at"], 37_630_000) - stable[turn])
    require(not ticket and not ready and not awaiting and admitted.keys() == calls.keys(), "incomplete receipts")
    edges = [(r.due, 1) for r in calls.values()] + [(t, -1) for t in first.values()]
    unready = max(accumulate((delta for _, delta in sorted(edges)), initial=0))
    due = sum(r.due for r in calls.values())
    total = sum(r.first for r in calls.values())
    entry = sum(admitted.values())
    progress = {f"admitted_{s}s": sum(t <= s * 1_000_000 for t in admitted.values()) for s in (20, 25, 30, 40)}
    return dict(n=len(calls), first_us=total - due, ready_us=sum(first.values()) - due,
                stable_ready_us=sum(stable.values()) - due, admission_us=entry - due,
                queue_us=entry - sum(stable.values()), admit_to_first_us=total - entry,
                queue_before_37630ms_us=early, peak_ready=peak, passed_initial=passed,
                shifted_ready=shifted, peak_unready=unready, before_last_get_us=sum(waits.values()),
                other_stable_ready_us=sum(stable.values()) - due - sum(waits.values()), **stats, **progress)


def prefill(log, limit):
    _, ok, body = log.partition('GET /health HTTP/1.1" 200 OK')
    pattern = r"^\[(.{19}) PID\d+\] Prefill batch, #new-seq: (\d+), .*?#running-req: (\d+),"
    batches = [(datetime.fromisoformat(t), int(n) + int(r)) for t, n, r in re.findall(pattern, body, re.M)]
    require(ok and batches and all(0 < n <= limit for _, n in batches), "invalid prefill log or limit")
    start = batches[0][0]
    used = [n for t, n in batches if 10 <= (t - start).total_seconds() < 30]
    full = used.count(limit)
    return dict(first_prefill_second=start.isoformat(), full_batches=full, prefill_batches=len(used),
                peak_running=max(n for _, n in batches), peak_running_10_30=max(used, default=None),
                full_pct=round(100 * full / len(used), 4) if used else None,
                mean_running=round(sum(used) / len(used), 4) if used else None)


def inspect(path):
    def read(name):
        return json.loads((path / f"{name}.json").read_text())

    record = read("finished")
    fp = record["fingerprint"]
    spec = fp["spec"]
    owner = read("owner")
    group = owner["group"]
    require(owner["policy"] == spec["policy"] and "turns" in group, "wrong owner or protocol")
    require(engine.digest(fp) == path.parent.name and fp["input"] == engine.digest(group), "changed identity")
    for name, sha in record["files"].items():
        require(engine.sha(path / name) == sha, f"changed {name}")
    barrier, command = read("barrier"), read("command")
    calls = client_turns(group, read("requests"), barrier)
    stats = timing(events(path / "events.jsonl.gz"), calls)
    audit = read("audit")["cohorts"]["all"]
    require(all(stats[k] == audit[k] for k in ("n", "first_us", "ready_us", "stable_ready_us", "admission_us",
                                               "wanted_pages", "accepted_pages")),
            "disagrees with audited metrics")
    for field in ("write_trimmed_pages", "demand_trimmed_pages"):
        require(stats[field] == audit.get(field, 0), "disagrees with capacity audit")
    log = (path / "server.log").read_text(encoding="utf8", errors="replace")
    limit = int(command[command.index("--max-running-requests") + 1])
    chunk = int(command[command.index("--chunked-prefill-size") + 1])
    tokens = group["gpu"] * int(command[command.index("--page-size") + 1])
    require("'schedule_policy': 'fcfs'" in log and "'enable_priority_scheduling': False" in log,
            "unexpected SGLang scheduling configuration")
    require(limit == group.get("max_running", 16) == spec.get("max_running", 16)
            and group.get("admission", "fcfs") == spec.get("admission", "fcfs")
            and int(command[command.index("--max-total-tokens") + 1]) == tokens
            and re.search(fr"max_total_num_tokens={tokens}, chunked_prefill_size={chunk}, .*?max_running_requests={limit},",
                          log), "unexpected runtime limits")
    return dict(run=path.parent.name, pack=spec["pack"], size=spec["size"], tier=spec["tier"], repeat=spec["repeat"],
                policy=spec["policy"], admission=group.get("admission", "fcfs"), max_running=limit,
                gpu=barrier["gpu"], host=barrier["host"], chunk=chunk, **stats, **prefill(log, limit))


def select(rows):
    """Minimize mean within-policy TTFT ratio to 16/FCFS on the calibration pack."""
    groups: dict = {}
    for r in rows:
        require((r["pack"], r["size"], r["tier"], r["repeat"], r["n"]) == ("cal", 256, "tight", 0, 1536),
                "unexpected calibration condition")
        group = groups.setdefault((r["max_running"], r["admission"]), {})
        require(r["policy"] not in group and r["first_us"] > 0, "duplicate or invalid score")
        group[r["policy"]] = r["first_us"]
    require((16, "fcfs") in groups and all(g.keys() == P1.keys() for g in groups.values()),
            "unbalanced admission screen")
    control = groups[16, "fcfs"]
    def score(config):
        value = sum(groups[config][name] / control[name] for name in P1) / len(P1)
        return value, config[0], ("fcfs", "ready", "plan").index(config[1])
    return min(groups, key=score)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempts", nargs="+", type=Path)
    parser.add_argument("--select", action="store_true", help="print the common limit and order for cal only")
    args = parser.parse_args()
    results = [inspect(p) for p in args.attempts]
    if args.select:
        controls = set()
        for path in args.attempts:
            fp = json.loads((path / "finished.json").read_text())["fingerprint"]
            spec = {k: v for k, v in fp["spec"].items() if k not in {"max_running", "admission", "policy"}}
            data = json.loads((path / "audit.json").read_text())
            controls.add(engine.digest([fp["sources"], spec, data["warm"], data["outputs"]]))
        require(len(controls) == 1, "different inputs, environment, code or outputs")
        print(*select(results))
        sys.exit(0)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
