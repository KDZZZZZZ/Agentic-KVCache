"""Join client completions to scheduler receipts by session and suspension."""
from collections import Counter, defaultdict
from typing import NamedTuple

from unified.audit.capacity import check_capacity, require, retention
from unified.audit.metrics import overlap
from unified.audit.parity import parity
from unified.core.state import Snapshot
from unified.policies.registry import policy
from unified.protocols.baseline import engine
from unified.protocols.copilot import PAGE

Turn = tuple[str, int]
TURN_EVENTS = {"suspend", "return", "ready", "admit", "reserve", "issue"}


class Recovery(NamedTuple):
    previous: int
    due: int
    pages: int
    sent: int
    first: int
    finished: int


def client_turns(group, data, barrier):
    anchor, turns = barrier["anchor"], group["turns"]
    require(data["barrier"] == barrier and barrier["storage_pages"] == 0, "invalid chain opening")
    require((barrier["gpu"], barrier["host"]) == (group["gpu"], group["host"]), "wrong capacity")
    require(len(data["replies"]) == len(group["sessions"]) * (turns + 1), "incomplete client chain")
    replies = iter(data["replies"])
    expected, ids = {}, {}
    for session in group["sessions"]:
        key, previous = session["key"], 0
        for turn in range(turns + 1):
            r = next(replies)
            rid = f"chain-{key}-{turn}"
            require(r["rid"] == rid and rid not in ids and len(r["ids"]) == 8, "wrong client output")
            ids[rid] = r["ids"]
            due, sent, first, finished = (r[k] - anchor for k in ("due", "sent", "first", "finished"))
            require(due == (previous + session["gaps"][turn - 1] if turn else 0)
                    and due <= sent <= first <= finished, "wrong client timing")
            if turn:
                expected[key, turn] = Recovery(previous, due, session["targets"][turn - 1], sent, first, finished)
            previous = finished
    require(engine.digest(ids) == data["output_sha256"], "model output hash mismatch")
    return expected


def inspect(rows, name, group, data, barrier):
    expected = client_turns(group, data, barrier)
    estimates = {r["key"]: r["estimate"] for r in group["sessions"]}
    turns = dict.fromkeys(estimates, 0)
    phases = dict.fromkeys(turns, "idle")
    first_ready: dict[Turn, int] = {}
    last_ready, covered = {}, {}
    seen, hinted = set(), set()
    timely: dict[Turn, set[int]] = defaultdict(set)
    skips: Counter[str] = Counter()
    totals: Counter[str] = Counter()
    reads = []
    holds: dict[str, tuple[int, int]] = {}
    ended = False

    def checked():
        nonlocal ended
        previous = last_wall = version = serial = 0
        ticket: dict | None = None
        state: Snapshot | None = None
        pending, plan = {}, {}
        wanted: dict[str, int] = {}
        skipped: list[str] = []
        for e in check_capacity(rows, holds, turns):
            kind, k, now, wall = e["kind"], e.get("key"), e["at"], e["wall_us"]
            require(not ended and previous <= now <= wall and last_wall <= wall, "bad receipt clock")
            previous, last_wall = now, wall
            version += kind == "decision"
            require(e["version"] == version, "wrong receipt epoch")
            if k is not None:
                require(k in turns, "unknown session")
                if kind == "suspend":
                    turns[k] += 1
                kt = (k, turns[k])
                if kind in TURN_EVENTS or "turn" in e:
                    require(e.get("turn") == turns[k], "wrong turn")
                if "due" in e:
                    require(kt in expected and expected[kt].due == e["due"], "wrong deadline")
            if kind == "decision":
                require(not wanted and not skipped, "missing plan receipt")
                state = Snapshot.decode(e["snapshot"])
                if "prefetched" in e["snapshot"]:
                    require(set(state.prefetched) == {k for k in turns if (k, turns[k]) in hinted},
                            "inconsistent prior prefetch")
                if state.host_floors is not None:
                    totals["capacity_audit"] = 1
                require((state.gpu.capacity, state.host.capacity) == (barrier["gpu"], barrier["host"]),
                        "changed capacity")
                require((state.page_us, state.batch) == (group["page_us"], group["batch"]),
                        "changed read geometry")
                require(0 <= state.host.write_reserved <= group["gpu"] // 2
                        and state.gpu.write_reserved == state.storage.write_reserved == 0,
                        "invalid write reservation")
                require({r.key for r in state.requests} == turns.keys(), "changed sessions")
                pending = {r.key: r for r in state.pending}
                misses = sum(not r.ready for r in pending.values())
                totals["competing_decisions"] += misses >= 2
                totals["peak_pending"] = max(totals["peak_pending"], len(pending))
                totals["peak_missing"] = max(totals["peak_missing"], misses)
                require(pending.keys() == {key for key, phase in phases.items()
                                           if phase in ("waiting", "returned", "ready")}, "untracked suspension")
                for r in pending.values():
                    ref = expected.get((r.key, r.turn))
                    require(ref and turns[r.key] == r.turn and r.estimate == estimates[r.key]
                            and (r.pages, r.due) == (ref.pages, ref.due),
                            "wrong suspension in plan")
                require({h.key: (h.version, h.count) for h in state.reservations if h.kind == "retention"}
                        == holds, "lost retention")
                require([(t.ticket, t.key, t.turn, t.start, t.count, t.version) for t in state.inflight_reads]
                        == ([(ticket["ticket"], ticket["key"], ticket["turn"], ticket["start"],
                              ticket["count"], ticket["version"])] if ticket else []), "lost transfer")
                plan = e["plan"]
                wanted = {key: n for key, n in plan["retention"].items() if n}
                totals["planning_ns"] += e["planning_ns"]
            elif kind == "suspend":
                require(phases[k] == "idle" and kt in expected and now >= expected[kt].previous
                        and e["pages"] == expected[kt].pages and 0 <= e["covered"] <= e["pages"],
                        "bad suspension")
                phases[k], covered[kt] = "waiting", e["covered"]
                totals["registration_us"] += wall - expected[kt].previous
                totals["late_registrations"] += wall > e["due"]
                totals["late_us"] += max(0, wall - e["due"])
                totals["window_us"] += max(0, e["due"] - wall)
                totals["initial_missing"] += e["pages"] - e["covered"]
            elif kind == "return":
                require(phases[k] == "waiting" and now >= e["due"], "unexpected return")
                phases[k] = "returned"
                # A prefix present at registration can be evicted and fetched again.
                pages = timely.pop(kt, set())
                dynamic = sum(i < covered[kt] for i in pages)
                totals["timely_pages"] += len(pages) - dynamic
                totals["dynamic_timely_pages"] += dynamic
                totals["all_timely_pages"] += len(pages)
            elif kind == "ready":
                require(phases[k] == "returned" and max(e["host"], e["gpu"]) == expected[kt].pages,
                        "incomplete ready prefix")
                phases[k], last_ready[kt] = "ready", wall
                first_ready.setdefault(kt, wall)
            elif kind == "new_miss":
                require(phases[k] in ("waiting", "returned", "ready"), "unexpected new miss")
                if phases[k] == "ready":
                    phases[k] = "returned"
            elif kind == "admit":
                require(phases[k] == "ready" and last_ready[kt] <= now
                        and expected[kt].sent <= now <= expected[kt].first, "invalid admission")
                phases[k] = "admitted"
                totals["admission_us"] += now - e["due"]
            elif kind == "batch_entry":
                require(phases[k] == "admitted" and e["prefix_tokens"] >= expected[kt].pages * PAGE,
                        "wrong batch prefix")
                phases[k] = "active"
            elif kind in ("release", "released"):
                before, after = ("active", "releasing") if kind == "release" else ("releasing", "idle")
                require(phases[k] == before, "unpaired release")
                phases[k] = after
            elif kind == "retention":
                retention(e, holds, wanted)
                totals["wanted_pages"] += e["wanted"]
                totals["accepted_pages"] += e["accepted"]
            elif kind == "trim":
                totals["accepted_pages"] -= e["before"] - e["keep"]
                totals[e["purpose"] + "_trimmed_pages"] += e["before"] - e["keep"]
            elif kind == "unpin":
                require(holds.pop(k, None) == (e["origin_version"], e["count"]), "bad unpin")
            elif kind == "evict":
                if e["tier"] == "host":
                    end = e["before"] - e["count"]
                    require(end >= holds.get(k, (0, 0))[1], "evicted pinned host prefix")
                    timely[kt].difference_update(range(end, e["before"]))
                if e["reason"] == "native_pressure":
                    totals["unplanned_evicted_pages"] += e["count"]
            elif kind == "reserve":
                serial += 1
                require(ticket is None and not wanted and e["ticket"] == serial and k in pending,
                        "invalid read reservation")
                ticket = e
            elif kind in ("issue", "promote", "transfer_done", "publish", "deviation"):
                if ticket is None or state is None or (k, e["ticket"]) != (ticket["key"], ticket["ticket"]):
                    raise ValueError("wrong ticket")
                if kind == "issue":
                    require(ticket["kind"] == "reserve" and state.version == version
                            and all(e[f] == ticket[f] for f in ("turn", "version", "start", "count")),
                            "wrong issue epoch or extent")
                    eligible = [key for key in plan["read_order"] if not pending[key].ready and
                                (pending[key].due <= now or (key in plan["prefetch"]
                                 and (key, turns[key]) not in hinted and state.now + plan["delays"][key] <= now))]
                    end = e["start"] + e["count"]
                    require(k in eligible and e["start"] == pending[k].host and e["demand"] == (now >= e["due"])
                            and 0 < e["count"] <= state.batch and end <= expected[kt].pages, "ineligible read")
                    skipped, ticket = eligible[:eligible.index(k)], dict(e)
                    if not e["demand"] and end == expected[kt].pages:
                        hinted.add(kt)
                    for page in range(e["start"], end):
                        totals["read_pages"] += 1
                        totals["reread_pages"] += (kt, page) in seen
                        seen.add((kt, page))
                elif kind == "deviation":
                    require(skipped and skipped == [key for key, _ in e["skipped"]], "wrong read order")
                    for _, reason in e["skipped"]:
                        require(reason in ("allocator_or_anchor", "capacity"), "unexplained deviation")
                        skips[reason] += 1
                    skipped = []
                    totals["order_deviations"] += 1
                elif kind == "promote":
                    require(ticket["kind"] == "issue" and not ticket["demand"] and now >= ticket["due"]
                            and not ticket.get("promoted"), "bad promotion")
                    ticket["promoted"] = True
                elif kind == "transfer_done":
                    require(ticket["kind"] == "issue" and not skipped, "incomplete read issue")
                    ticket["kind"] = kind
                else:
                    require(ticket["kind"] == "transfer_done" and ticket["version"] == e["origin_version"]
                            and (ticket["start"], ticket["count"]) == (e["start"], e["count"])
                            and ticket["at"] <= e["get_start_us"] <= e["get_end_us"] <= wall,
                            "bad publication")
                    reads.append((e["get_start_us"], e["get_end_us"], wall))
                    if not ticket["demand"] and wall <= ticket["due"]:
                        timely[kt].update(range(e["start"], e["start"] + e["count"]))
                    ticket = None
            elif kind == "complete":
                require(not ticket and not holds and not wanted and not skipped, "leaked reservation")
                ended = True
            else:
                require(kind in ("gain", "blocked", "defer", "capacity", "capacity_done", "spare_evict"),
                        f"unexpected receipt {kind}")
            yield e

    checks = parity(checked(), policy(name))
    require(ended and all(p == "idle" for p in phases.values()) and first_ready.keys() == expected.keys(),
            "incomplete recovery chain")
    names = ("read_pages", "reread_pages", "timely_pages", "dynamic_timely_pages", "all_timely_pages",
             "initial_missing", "wanted_pages",
             "accepted_pages", "unplanned_evicted_pages", "order_deviations", "admission_us",
             "registration_us", "late_registrations", "late_us", "window_us",
             "competing_decisions", "peak_pending", "peak_missing")
    metrics = {key: totals[key] for key in names}
    if totals["capacity_audit"]:
        metrics.update(write_trimmed_pages=totals["write_trimmed_pages"],
                       demand_trimmed_pages=totals["demand_trimmed_pages"])
    metrics.update(overlap([(r.due, first_ready[k]) for k, r in expected.items()], reads))
    metrics.update(n=len(expected), ready_us=sum(first_ready[k] - r.due for k, r in expected.items()),
                   stable_ready_us=sum(last_ready[k] - r.due for k, r in expected.items()),
                   first_us=sum(r.first - r.due for r in expected.values()),
                   finished_us=sum(r.finished - r.due for r in expected.values()))
    return dict(cohorts={"all": metrics}, planning_ns=totals["planning_ns"], replans=checks - 1,
                parity=checks, skipped=dict(skips), outputs=data["output_sha256"],
                warm=engine.digest({k: barrier[k] for k in ("gpu", "host", "storage_pages")}))
