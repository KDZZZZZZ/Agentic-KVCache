"""Independently replay the full event stream and derive paired cohort metrics."""
from collections import Counter, defaultdict
from itertools import pairwise
import json
from unified.audit.capacity import check_capacity, require, retention
from unified.audit.parity import parity
from unified.audit.capacity import verify_protocol
from unified.core.events import events
from unified.core.state import Snapshot
from unified.executor.reclamation import protocol
from unified.policies.registry import policy
from unified.protocols.baseline import engine
from unified.protocols.copilot import reference
from unified.protocols.trial import write, workload


def overlap(waits, reads):
    """Integrate the number of not-yet-ready returns over the single read lane."""
    def area(start, end):
        return sum(max(0, min(b, end) - max(a, start)) for a, b in waits)

    elapsed = reading = publishing = last = 0
    for start, end, visible in reads:
        require(last <= start <= end <= visible, "overlapping or invalid read intervals")
        elapsed += end - start
        reading += area(start, end)
        publishing += area(end, visible)
        last = visible
    return dict(get_us=elapsed, wait_during_get_us=reading, wait_during_publish_us=publishing,
                wait_outside_io_us=sum(b - a for a, b in waits) - reading - publishing)


def outputs(data, barrier, group):
    sessions = group["sessions"]
    require(data["barrier"] == barrier and barrier["storage_pages"] == sum(r["pages"] for r in sessions),
            "incomplete warm storage")
    ids = {}
    streaming = any("first" in r or "due" in r for r in data["replies"])
    for phase, prefix, length in (("warm", "warm-", 1), ("replies", "restore-", 8)):
        for row, expected in zip(data[phase], sessions, strict=True):
            require(row["rid"] == prefix + expected["key"] and len(row["ids"]) == length,
                    "missing or mismatched output")
            require(row["sent"] <= row["finished"] and
                    (row["finished"] <= barrier["anchor"] if phase == "warm"
                     else row["sent"] >= barrier["anchor"]), "request outside phase")
            if streaming and phase == "replies":
                require(row.get("due") == barrier["anchor"] + expected["due"]
                        and "first" in row and row["due"] <= row["sent"] <= row["first"] <= row["finished"],
                        "wrong restore timing")
            ids[row["rid"]] = row["ids"]
    require(engine.digest(ids) == data["output_sha256"], "model output hash mismatch")
    return data["output_sha256"]


def inspect(rows, name, group, physical=False, replies=None):
    stats: dict[str, Counter] = defaultdict(Counter)
    previous = -1
    ticket: dict | None = None
    opening = None
    holds: dict[str, tuple[int, int]] = {}
    seen, timely, deviations = set(), set(), {}
    first: dict[str, int] = {}
    last, admitted, released, arrived = {}, {}, set(), set()
    skips: Counter[str] = Counter()
    reads = []
    hints: set[str] = set()
    entries = set()
    plans = cost = 0
    ended = False
    keys = {r["key"] for r in group["sessions"]}

    def checked():
        nonlocal previous, ticket, plans, cost, opening, ended
        plan: dict = {}
        state = None
        wanted: dict[str, int] = {}
        for e in check_capacity(rows, holds, keys):
            kind, now, key = e["kind"], e["at"], e.get("key")
            wall = e.get("wall_us", now)
            require(not ended and now >= previous, "clock reversal or trailing receipt")
            previous = now
            d = stats[key]
            if kind == "decision":
                require(not wanted, "missing retention outcome")
                state = Snapshot.decode(e["snapshot"])
                if "prefetched" in e["snapshot"]:
                    require(set(state.prefetched) == hints, "inconsistent prior prefetch")
                if opening is None:
                    opening = state
                require({h.key: (h.version, h.count) for h in state.reservations if h.kind == "retention"}
                        == holds, "lost live retention")
                require([t.ticket for t in state.inflight_reads] ==
                        ([ticket["ticket"]] if ticket else []), "transfer lost across replan")
                plans += 1
                cost += e["planning_ns"]
                plan = e["plan"]
                wanted = {k: n for k, n in plan["retention"].items() if n}
            elif kind == "retention":
                retention(e, holds, wanted)
                d["wanted"] += e["wanted"]
                d["accepted"] += e["accepted"]
            elif kind == "trim":
                d["accepted"] -= e["before"] - e["keep"]
                d[e["purpose"] + "_trimmed_pages"] += e["before"] - e["keep"]
            elif kind == "unpin":
                require(holds.pop(key, None) == (e["origin_version"], e["count"]), "wrong unpin")
            elif kind == "evict":
                if e["tier"] == "host":
                    end = e["before"] - e["count"]
                    require(end >= holds.get(key, (0, 0))[1], "evicted accepted retention")
                    for i in range(end, e["before"]):
                        timely.discard((key, i))
                d[e["tier"] + "_evicted"] += e["count"]
                if e["reason"] == "native_pressure":
                    d["unplanned"] += e["count"]
            elif kind == "return":
                require(key not in arrived and now >= e["due"], "unexpected return")
                arrived.add(key)
                if opening:
                    r = next(r for r in opening.requests if r.key == key)
                    d["timely"] = sum((key, i) in timely for i in range(r.covered, r.pages))
            elif kind == "ready":
                require(key in arrived and key not in admitted, "unexpected ready")
                first.setdefault(key, wall)
                last[key] = wall
            elif kind == "new_miss":
                last.pop(key, None)
            elif kind == "admit":
                require(key in last and key not in admitted and now >= last[key], "premature admission")
                admitted[key] = now
            elif kind == "batch_entry":
                require(key in admitted and key not in entries, "unexpected native admission")
                entries.add(key)
            elif kind == "release":
                require(key in admitted and not d["release"], "bad release")
                d["release"] = 1
            elif kind == "released":
                require(d["release"] and key not in released, "bad release acknowledgement")
                released.add(key)
            elif kind == "reserve":
                require(not ticket and plan and not wanted, "overlapping reservation")
                ticket = e
            elif kind in ("issue", "transfer_done", "promote", "publish", "discard"):
                if ticket is None or state is None or e["ticket"] != ticket["ticket"] or key != ticket["key"]:
                    raise ValueError("wrong ticket")
                if kind == "issue":
                    require(ticket["kind"] == "reserve" and e["version"] == state.version
                            and e["count"] == ticket["count"] and e["start"] == ticket["start"],
                            "invalid extent or epoch")
                    ticket = dict(e)
                    table = {r.key: r for r in state.pending}
                    eligible = [k for k in plan["read_order"] if not table[k].ready and
                                (table[k].due <= now or (k in plan["prefetch"] and k not in hints and
                                 state.now + plan["delays"][k] <= now))]
                    require(key in eligible and e["demand"] == (table[key].due <= now)
                            and e["start"] == table[key].host and 0 < e["count"] <= state.batch
                            and e["start"] + e["count"] <= table[key].pages, "ineligible read")
                    skipped = eligible[:eligible.index(key)]
                    if skipped:
                        deviations[e["ticket"]] = skipped
                    if not e["demand"] and e["start"] + e["count"] == table[key].pages:
                        hints.add(key)
                    for i in range(e["start"], e["start"] + e["count"]):
                        d["read"] += 1
                        d["reread"] += (key, i) in seen
                        seen.add((key, i))
                elif kind == "promote":
                    require(not ticket["demand"] and now >= ticket["due"] and not ticket.get("promoted"),
                            "bad promotion")
                    ticket["promoted"] = True
                    d["promotions"] += 1
                elif kind == "transfer_done":
                    require(ticket["kind"] == "issue", "completion without issue")
                    ticket["kind"] = "transfer_done"
                else:
                    require(kind == "publish" and ticket["kind"] == "transfer_done"
                            and e["count"] == ticket["count"] and e["start"] == ticket["start"]
                            and e["origin_version"] == ticket["version"], "unpublished read")
                    if physical:
                        require(0 <= e["get_start_us"] <= e["get_end_us"] <= wall, "invalid GET timing")
                        reads.append((e["get_start_us"], e["get_end_us"], wall))
                    if not ticket["demand"] and wall <= ticket["due"]:
                        for i in range(e["start"], e["start"] + e["count"]):
                            timely.add((key, i))
                    ticket = None
            elif kind == "deviation":
                require(deviations.pop(e["ticket"], None) == [k for k, why in e["skipped"]],
                        "order deviation mismatch")
                d["deviations"] += 1
                for _, why in e["skipped"]:
                    require(why in ("capacity", "allocator_or_anchor"), "unexplained skipped read")
                    skips[why] += 1
            elif kind == "complete":
                require(not ticket and not holds and not deviations and not wanted, "leak or unexplained order")
                ended = True
            yield e

    checks = parity(checked(), policy(name))  # No Rust library during independent replay.
    if not ended or plans != checks or opening is None:
        raise ValueError("incomplete stream")
    require(released == set(first) == set(admitted) == keys and len(keys) == len(opening.requests)
            and (not physical or entries == keys), "incomplete wave")
    p1 = reference(group, name, opening)
    for i, (r, expected) in enumerate(zip(opening.requests, group["sessions"])):
        require((r.key, r.pages, r.due, r.estimate) ==
                tuple(expected[k] for k in ("key", "pages", "due", "estimate")), "wrong input")
        stats[r.key].update(dict(missing=r.pages - r.covered, ready=first[r.key] - r.due,
                                 stable=last[r.key] - r.due, admission=admitted[r.key] - r.due,
                                 j=p1[r.key] if p1 else 0))
        if replies is not None:
            reply = replies[i]
            admission = admitted[r.key] - r.due + reply["due"]
            require(reply["sent"] <= admission <= reply["first"], "admission outside restore")
            stats[r.key]["first_us"] = reply["first"] - reply["due"]
    result = {}
    for label, selected in (
        ("all", opening.requests), ("opening", [r for r in opening.requests if r.gpu < r.pages]),
        ("storage", [r for r in opening.requests if not r.ready])
    ):
        a: Counter = sum((stats[r.key] for r in selected), Counter())
        result[label] = dict(
            n=len(selected), ready_us=a["ready"], stable_ready_us=a["stable"], admission_us=a["admission"],
            p1_J_us=a["j"] if p1 else None, read_pages=a["read"], reread_pages=a["reread"],
            initial_missing=a["missing"], timely_pages=a["timely"],
            timely_fraction=a["timely"]/a["missing"] if a["missing"] else None,
            wanted_pages=a["wanted"], accepted_pages=a["accepted"],
            retention_fraction=a["accepted"]/a["wanted"] if a["wanted"] else None,
            unplanned_evicted_pages=a["unplanned"], gpu_evicted_pages=a["gpu_evicted"],
            host_evicted_pages=a["host_evicted"], promotions=a["promotions"], order_deviations=a["deviations"])
        if opening.host_floors is not None:
            result[label].update(write_trimmed_pages=a["write_trimmed_pages"],
                                 demand_trimmed_pages=a["demand_trimmed_pages"])
        if physical:
            result[label]["first_us"] = a["first_us"] if replies is not None else None
            result[label].update(overlap([(r.due, first[r.key]) for r in selected], reads))
    warm = engine.digest([(r.key, r.gpu, r.host) for r in opening.requests])
    return dict(cohorts=result, planning_ns=cost, replans=plans - 1, parity=checks,
                skipped=dict(skips), warm=warm, last_us=previous)


def check_storage(group, drained):
    # Shrinking keeps old files. Each later extension writes a fresh private suffix.
    expected = sum(t[0] + sum(max(0, b - a) for a, b in pairwise(t))
                   for t in (s["targets"] for s in group["sessions"]))
    require(drained.get("storage_pages") == expected, "incomplete final storage")


def audit(dest):
    record = json.loads((dest / "finished.json").read_text())
    fp = record["fingerprint"]
    spec = fp["spec"]
    group = workload(spec)
    require(engine.digest(fp) == dest.parent.name and fp["input"] == engine.digest(group), "wrong identity")
    for f, sha in record["files"].items():
        require(engine.sha(dest / f) == sha, "file changed: " + f)
    physical = spec["backend"] == "sglang"
    stream = events(dest / "events.jsonl.gz")
    if "reclaim" in spec:
        stream = verify_protocol(stream, protocol(spec["policy"], spec["reclaim"]))
    if physical:
        data = json.loads((dest / "requests.json").read_text())
        barrier = json.loads((dest / "barrier.json").read_text())
        if "reclaim" in spec:
            expected = protocol(spec["policy"], spec["reclaim"])
            require((barrier.get("reclaim"), barrier.get("respect_order")) == expected
                    and spec["respect_order"] == expected.respect_order, "wrong reclamation protocol")
    if "turns" in group:
        from .chain import inspect as inspect_chain
        check_storage(group, json.loads((dest / "drained.json").read_text()))
        report = inspect_chain(stream, spec["policy"], group, data, barrier)
    else:
        replies = None
        if physical:
            digest = outputs(data, barrier, group)
            if "first" in data["replies"][0]:  # Older non-streaming pilots have no TTFT.
                replies = data["replies"]
        report = inspect(stream, spec["policy"], group, physical, replies)
        if physical:
            report["outputs"] = digest
    write(dest / "audit.json", report)
    return report
