"""Independently replay the full event stream and derive paired cohort metrics."""
from collections import Counter, defaultdict
import json
from unified.audit.parity import parity
from unified.core.events import events
from unified.core.state import Snapshot
from unified.policies.registry import policy
from unified.protocols.baseline import engine
from unified.protocols.copilot import reference, wave
from unified.protocols.trial import write


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def inspect(rows, name, group, physical=False):
    stats = defaultdict(Counter)
    previous = -1
    ticket = opening = None
    holds, seen, timely, deviations = {}, set(), set(), {}
    first, last, admitted, released, arrived = {}, {}, {}, set(), set()
    hints, skips, entries = set(), Counter(), set()
    plans = cost = 0
    ended = False

    def checked():
        nonlocal previous, ticket, plans, cost, opening, ended
        plan = state = None
        wanted = {}
        for e in rows:
            kind, now, key = e["kind"], e["at"], e.get("key")
            wall = e.get("wall_us", now)
            require(not ended and now >= previous, "clock reversal or trailing receipt")
            previous = now
            d = stats[key]
            if kind == "decision":
                require(not wanted, "missing retention outcome")
                state = Snapshot.decode(e["snapshot"])
                if opening is None:
                    opening = state
                require({h.key: h.count for h in state.reservations if h.kind == "retention"} ==
                        {k: n for k, (_, n) in holds.items()}, "lost live retention")
                require([t.ticket for t in state.inflight_reads] ==
                        ([ticket["ticket"]] if ticket else []), "transfer lost across replan")
                plans += 1
                cost += e["planning_ns"]
                plan = e["plan"]
                wanted = {k: n for k, n in plan["retention"].items() if n}
            elif kind == "retention":
                require(key not in holds and wanted.pop(key, None) == e["wanted"]
                        and e["accepted"] in (0, e["wanted"]), "retention mismatch")
                d["wanted"] += e["wanted"]
                d["accepted"] += e["accepted"]
                if e["accepted"]:
                    holds[key] = (e["version"], e["accepted"])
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
                require(ticket and e["ticket"] == ticket["ticket"] and key == ticket["key"], "wrong ticket")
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
    require(ended and plans == checks, "incomplete stream")
    keys = {r["key"] for r in group["sessions"]}
    require(released == set(first) == set(admitted) == keys and len(keys) == len(opening.requests)
            and (not physical or entries == keys), "incomplete wave")
    p1 = reference(group, name, opening)
    for r, expected in zip(opening.requests, group["sessions"]):
        require((r.key, r.pages, r.due, r.estimate) ==
                tuple(expected[k] for k in ("key", "pages", "due", "estimate")), "wrong input")
        stats[r.key].update(dict(missing=r.pages - r.covered, ready=first[r.key] - r.due,
                                 stable=last[r.key] - r.due, admission=admitted[r.key] - r.due,
                                 j=p1[r.key] if p1 else 0))
    result = {}
    for label, selected in (
        ("all", opening.requests), ("opening", [r for r in opening.requests if r.gpu < r.pages]),
        ("storage", [r for r in opening.requests if not r.ready])
    ):
        a = sum((stats[r.key] for r in selected), Counter())
        result[label] = dict(
            n=len(selected), ready_us=a["ready"], stable_ready_us=a["stable"], admission_us=a["admission"],
            p1_J_us=a["j"] if p1 else None, read_pages=a["read"], reread_pages=a["reread"],
            initial_missing=a["missing"], timely_pages=a["timely"],
            timely_fraction=a["timely"]/a["missing"] if a["missing"] else None,
            wanted_pages=a["wanted"], accepted_pages=a["accepted"],
            retention_fraction=a["accepted"]/a["wanted"] if a["wanted"] else None,
            unplanned_evicted_pages=a["unplanned"], gpu_evicted_pages=a["gpu_evicted"],
            host_evicted_pages=a["host_evicted"], promotions=a["promotions"], order_deviations=a["deviations"])
    warm = engine.digest([(r.key, r.gpu, r.host) for r in opening.requests])
    return dict(cohorts=result, planning_ns=cost, replans=plans - 1, parity=checks,
                skipped=dict(skips), warm=warm, last_us=previous)


def audit(dest):
    record = json.loads((dest / "finished.json").read_text())
    fp = record["fingerprint"]
    spec = fp["spec"]
    group = wave(spec["pack"], spec["size"])
    require(engine.digest(fp) == dest.parent.name and fp["input"] == engine.digest(group), "wrong identity")
    for f, sha in record["files"].items():
        require(engine.sha(dest / f) == sha, "file changed: " + f)
    physical = spec["backend"] == "sglang"
    report = inspect(events(dest / "events.jsonl.gz"), spec["policy"], group, physical)
    if physical:
        report["outputs"] = json.loads((dest / "requests.json").read_text())["output_sha256"]
    write(dest / "audit.json", report)
    return report
