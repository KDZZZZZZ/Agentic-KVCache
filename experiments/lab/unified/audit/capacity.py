"""Independent checks for host allocation receipts, including partial pin trims."""


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify_protocol(rows, expected):
    """Scope read-only predecessor protection to the actual target and epoch."""
    order = {}
    for e in rows:
        if e["kind"] == "decision":
            order = {key: i for i, key in enumerate(e["plan"]["read_order"])}
        elif e["kind"] == "capacity":
            protect = expected.respect_order and e["purpose"] != "write"
            require(e.get("reclaim") == expected.mode and e.get("respect_order") == protect,
                    "wrong effective victim rule")
            if protect:
                target = e["target"]
                require(target in order and all(k not in order or order[k] > order[target]
                                                for k, _, _ in e["cuts"]), "predecessor reclaimed")
        yield e


def retention(e, holds, wanted):
    k, cut, accepted = e["key"], e["wanted"], e["accepted"]
    require(wanted.pop(k, None) == cut and accepted in (0, cut), "retention mismatch")
    if e.get("reason") == "renewed":
        require(holds.get(k) == (e.get("origin_version"), cut) and accepted == cut
                and e["origin_version"] < e["version"], "invalid retention renewal")
    else:
        require(k not in holds, "duplicate hold")
    if accepted:
        holds[k] = (e["version"], accepted)


def _receipts(e, holds, turns, busy, flight):
    target, purpose, gap = e["target"], e["purpose"], e["gap"]
    require(target in turns and e["turn"] == turns[target] and purpose in ("write", "demand", "prefetch"),
            "wrong capacity target")
    require(type(e["commit"]) is bool and type(e["feasible"]) is bool and (e["commit"] or purpose == "write")
            and e["requested"] > 0 and e["free"] >= 0 and gap == max(0, e["requested"] - e["free"]),
            "invalid capacity request")
    require(e.get("window_ok", True) or (purpose == "write" and not e["feasible"]), "write window exceeded")
    if not (e["commit"] and e["feasible"]):
        require(not e["cuts"] and not e["protected_gap"], "reclaim without approval")
        return
    if e.get("unprotected") is not None:
        require(e["unprotected"] >= 0 and e["protected_gap"] == max(0, gap - e["unprotected"]),
                "excessive protection trim")
    seen = set()
    total = trimmed = 0
    for key, end, keep in e["cuts"]:
        require(key not in seen and key != target and key not in busy and key != flight
                and 0 <= keep < end, "illegal capacity victim")
        seen.add(key)
        total += end - keep
        require(total <= gap, "over-reclaim")
        if key.startswith("@"):
            require(key[1:].isdigit(), "unknown spare")
            yield dict(kind="spare_evict", leaf=key, count=end - keep)
            continue
        require(key in turns, "unknown capacity victim")
        origin, before = holds.get(key, (0, 0))
        require(before <= end, "retention beyond victim end")
        if keep < before:
            trimmed += before - keep
            require(purpose != "prefetch" and trimmed <= e["protected_gap"], "unjustified trim")
            yield dict(kind="trim", key=key, before=before, keep=keep, purpose=purpose, origin_version=origin)
            if keep:
                holds[key] = origin, keep
            else:
                del holds[key]
        yield dict(kind="evict", tier="host", key=key, before=end, count=end - keep)
    require(total == gap and trimmed == e["protected_gap"], "reclaim does not match deficit")
    yield dict(kind="capacity_done", purpose=purpose, requested=e["requested"], gap=gap,
               free=e["free"], reclaimed=total, free_after=e["free"] + total)


def check_capacity(rows, holds, keys):
    """Consume each committed transaction in order. Other events pass through unchanged."""
    rows = iter(rows)
    turns = dict.fromkeys(keys, 0)
    busy: set[str] = set()
    flight = grant = purpose = None
    strict = False
    for e in rows:
        kind, k = e["kind"], e.get("key")
        if kind == "capacity":
            grant = None
            yield e
            for expected in _receipts(e, holds, turns, busy, flight):
                actual: dict = next(rows, {})
                require(actual and actual.get("version") == e["version"] and actual.get("target") == e["target"]
                        and all(actual.get(name) == value for name, value in expected.items()),
                        "missing or mismatched capacity receipt")
                if actual["kind"] == "evict":
                    require(actual["reason"] in ("idle", "plan"), "unexpected reclaim reason")
                yield actual
            if e["purpose"] != "write" and e["feasible"]:
                grant = (e["target"], e["turn"], e["requested"], e["purpose"])
            strict = True
            continue
        if kind == "decision":
            strict |= "host_floors" in e["snapshot"]
            grant = None
        elif kind == "suspend":
            turns[k] = e["turn"]
        elif kind in ("ready", "admit"):
            busy.add(k)
        elif kind in ("new_miss", "released"):
            busy.discard(k)
        elif kind == "reserve":
            if strict:
                if grant is None or grant[:3] != (k, e["turn"], e["count"]):
                    raise ValueError("reservation without capacity")
                purpose = grant[3]
            flight, grant = k, None
        elif kind == "issue" and strict:
            require(flight == k and e["demand"] == (purpose == "demand"), "wrong read purpose")
        elif kind in ("publish", "discard"):
            flight = purpose = None
        elif kind == "evict" and strict and e["tier"] == "host":
            require(e["reason"] == "native_pressure", "unplanned host eviction")
        elif kind in ("trim", "spare_evict", "capacity_done"):
            raise ValueError("orphan capacity receipt")
        yield e
