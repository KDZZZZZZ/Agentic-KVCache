"""Stream the P3a chain receipts. Physical GET times never drive the logical clock."""
from collections import Counter
from dataclasses import dataclass

from unified.audit.capacity import check_capacity, require, retention, verify_protocol
from unified.executor.reclamation import protocol


@dataclass
class _Session:
    targets: list[int]
    gaps: list[int]
    phase: str = "initial"
    turn: int = 0
    pages: int = 0
    resident: int = 0
    due: int = 0
    ready: int = 0
    end: int = 0
    grant: int | None = None

    @property
    def delta(self):
        return self.targets[self.turn] - self.pages if self.turn < len(self.targets) else 0


def audit(rows, group, name, rule):
    """Return cumulative times and page counts, excluding initial calls from recovery waits."""
    sessions = {s["key"]: _Session(s["targets"], s["gaps"]) for s in group["sessions"]}
    require(rule == protocol(name, "lru") and group["turns"] == 6 and sessions
            and len(sessions) == len(group["sessions"])
            and all(len(s.targets) == len(s.gaps) == 6 for s in sessions.values()), "wrong host protocol")
    holds: dict[str, tuple[int, int]] = {}
    wanted: dict[str, int] = {}
    deferred: set[str] = set()
    stats: Counter[str] = Counter()
    free = group["host"]
    running = previous = version = serial = last_get = 0
    ticket = None
    ended = False
    for e in check_capacity(verify_protocol(rows, rule), holds, sessions):
        kind, key, now = e["kind"], e.get("key"), e["at"]
        version += kind == "decision"
        require(not ended and now >= previous and e["version"] == version, "bad clock or epoch")
        previous = now
        if kind == "decision":
            deferred.clear()
            require(not wanted, "missing retention")
            wanted = {k: n for k, n in e["plan"]["retention"].items() if n}
            stats["planning_ns"] += e["planning_ns"]
            continue
        if kind == "capacity":
            require(e["free"] == free, "wrong allocator balance")
            continue
        if kind == "capacity_done":
            require(e["free_after"] == free >= e["requested"], "wrong reclaimed capacity")
            if e["purpose"] == "write":
                target = sessions[e["target"]]
                require(target.phase in ("initial", "ready", "verified") and target.grant is None
                        and target.delta == e["requested"], "wrong write grant")
                target.grant = now
                free -= e["requested"]
            continue
        if kind == "complete":
            require(not running and not holds and not wanted and ticket is None
                    and e["host_free"] == free == group["host"] - sum(s.resident for s in sessions.values())
                    and all(s.phase == "done" for s in sessions.values()), "incomplete host chain")
            ended = True
            continue
        require(key in sessions, "unknown host session")
        s = sessions[key]
        advance = kind in ("host_write", "host_shrink", "suspend")
        if advance or kind in ("initial_admit", "initial_done", "return", "ready", "verified", "admit",
                               "reserve", "issue"):
            require(e.get("turn") == s.turn + advance, "wrong turn")
        if "due" in e and kind != "suspend":
            require(e["due"] == s.due, "wrong deadline")
        if kind in ("initial_admit", "admit"):
            if kind == "initial_admit":
                require(s.phase == "initial", "duplicate initial admission")
            else:
                require(s.phase == "verified" and s.end == now >= s.ready, "unverified admission")
                stats["n"] += 1
                stats["ready_us"] += s.ready - s.due
                stats["admission_us"] += now - s.due
                stats["queue_us"] += now - s.ready
            require(s.grant == (now if s.delta > 0 else None), "missing write grant")
            s.grant = None
            running += 1
            require(running <= group["max_running"], "admission limit exceeded")
            stats["peak_running"] = max(stats["peak_running"], running)
            s.phase, s.end = "active", now + group["hold_us"]
        elif kind == "release":
            require(s.turn and s.phase == "active" and now == s.end, "wrong release")
            s.phase = "releasing"
        elif kind in ("initial_done", "released"):
            expected = ("released", "releasing") if s.turn else ("initial_done", "active")
            require(now == s.end and (kind, s.phase) == expected, "wrong completion")
            running -= 1
            s.phase = "done" if s.turn == group["turns"] else "finished"
        elif kind in ("host_write", "host_shrink"):
            require(s.phase == "finished" and s.end == now and e["count"] > 0, "unexpected resize")
            if kind == "host_write":
                require(e["start"] == s.pages and e["count"] == s.delta and e["write_us"] >= 0,
                        "wrong host write")
                stats["written_pages"] += e["count"]
                stats["write_us"] += e["write_us"]
            else:
                require(e["count"] == -s.delta, "wrong shrink")
                free += e["count"]
            s.resident += s.delta
            s.phase = "resized"
        elif kind == "suspend":
            require(s.phase == ("resized" if s.delta else "finished") and now == s.end
                    and e["pages"] == e["covered"] == s.resident == s.targets[s.turn]
                    and e["due"] == now + s.gaps[s.turn], "wrong suspension")
            s.turn += 1
            s.phase, s.pages, s.due = "waiting", e["pages"], e["due"]
        elif kind == "return":
            require(s.phase == "waiting" and now == s.due, "wrong return")
            s.phase = "returned"
            s.ready = now if s.resident == s.pages else -1
            if ticket and now < ticket["at"] + ticket["count"] * group["page_us"]:
                stats["returns_in_read"] += 1
                stats["hits_in_read"] += s.resident == s.pages
        elif kind == "ready":
            require(s.phase == "returned" and now == s.ready >= s.due and e["host"] == s.resident == s.pages,
                    "wrong readiness time")
            s.phase, s.ready = "ready", now
        elif kind == "verified":
            require(s.phase == "ready" and e["count"] == s.pages, "wrong verified prefix")
            s.phase, s.end = "verified", now
            stats["verified_pages"] += e["count"]
        elif kind == "retention":
            retention(e, holds, wanted)
        elif kind == "unpin":
            require(holds.pop(key, None) == (e["origin_version"], e["count"]), "wrong unpin")
        elif kind == "evict":
            require(e["tier"] == "host" and e["before"] == s.resident and e["count"] > 0
                    and s.resident - e["count"] >= holds.get(key, (0, 0))[1], "wrong eviction")
            free += e["count"]
            s.resident -= e["count"]
        elif kind == "defer":
            require(e["reason"] in ("capacity", "allocator_or_anchor"), "unsupported deferral")
            deferred.add(key)
        elif kind == "reserve":
            serial += 1
            limit = min(free, s.pages - s.resident, group["batch"])
            require(ticket is None and e["ticket"] == serial and s.phase in ("waiting", "returned")
                    and e["start"] == s.resident and 0 < e["count"] <= limit, "wrong reservation")
            ticket = e
            free -= e["count"]
        elif kind in ("issue", "promote", "transfer_done", "publish"):
            if ticket is None or (key, e["ticket"]) != (ticket["key"], ticket["ticket"]):
                raise ValueError("wrong read ticket")
            if kind == "issue":
                require(ticket["kind"] == "reserve" and e["demand"] == (now >= s.due)
                        and all(e[f] == ticket[f] for f in ("at", "start", "count", "version")), "wrong issue")
                if not e["demand"]:
                    demands = {k for k, r in sessions.items() if r.phase == "returned" and r.resident < r.pages}
                    require(demands <= deferred, "prefetch bypassed untried demand")
                    stats["prefetch_reads"] += 1
                    stats["prefetch_after_deferral"] += bool(demands)
                deferred.clear()
                ticket = e
            elif kind == "promote":
                require(ticket["kind"] == "issue" and not ticket["demand"] and now == s.due, "wrong promotion")
                ticket = dict(ticket, demand=True)
            elif kind == "transfer_done":
                require(ticket["kind"] == "issue" and now == ticket["at"] + ticket["count"] * group["page_us"],
                        "wrong logical read time")
                ticket = dict(ticket, kind=kind, at=now)
            else:
                require(ticket["kind"] == "transfer_done" and ticket["at"] == now
                        and ticket["version"] == e["origin_version"] and e["start"] == ticket["start"]
                        and e["count"] == ticket["count"] and last_get <= e["get_start_us"] <= e["get_end_us"],
                        "wrong publication")
                last_get = e["get_end_us"]
                stats["get_us"] += last_get - e["get_start_us"]
                stats["read_pages"] += e["count"]
                s.resident += e["count"]
                if s.phase == "returned" and s.resident == s.pages:
                    s.ready = now
                ticket = None
        else:
            require(kind in ("trim", "deviation"), f"unexpected host receipt {kind}")
    require(ended, "missing completion")
    fields = ("n", "ready_us", "admission_us", "queue_us", "get_us", "write_us", "read_pages",
              "written_pages", "verified_pages", "peak_running", "planning_ns", "returns_in_read",
              "hits_in_read", "prefetch_reads", "prefetch_after_deferral")
    return {field: stats[field] for field in fields}
