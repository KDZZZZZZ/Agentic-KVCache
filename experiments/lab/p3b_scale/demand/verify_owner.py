"""Reconcile retention boundaries, physical host releases and logical windows."""
from collections import deque

from p3b_scale.demand.coverage import full_host


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def registry_acks(events, limit, *, native_fifo=False):
    """Verify the registry separately from the four nonterminal hint slots."""
    if native_fifo:
        # ReadLane owns the native single-action ACK. Only ReceiptEngine emits
        # registry events. verify_windows still checks each single-action result.
        require(not any(e["event"].startswith("registry_ack_") for e in events),
                "Unexpected asynchronous registry event on native FIFO")
        return {}
    pending: set[str] = set()
    terminal: set[str] = set()
    closed: set[str] = set()
    peak = overlap = 0
    for e in events:
        event, msg = e["event"], e.get("batch_message_id")
        if event == "action_submit" and e["kind"] == "prefetch":
            overlap += bool(pending)
        elif event == "action_end" and e["kind"] == "prefetch":
            require(msg and msg not in terminal and e["update"]["quiescent"], "Invalid registry terminal")
            terminal.add(msg)
        elif event == "registry_ack_start":
            require(msg in terminal and msg not in pending and msg not in closed and len(pending) < limit,
                    "Unexpected registry acknowledgement")
            pending.add(msg)
            peak = max(peak, len(pending))
        elif event == "registry_ack_end":
            require(msg in pending, "Unmatched registry acknowledgement")
            pending.remove(msg)
            closed.add(msg)
        elif event == "registry_ack_failed":
            raise ValueError("Registry acknowledgement failed")
    require(not pending and closed == terminal, "Incomplete registry acknowledgements")
    return dict(registry_ack_count=len(closed), peak_registry_acks=peak, submits_during_ack=overlap)


def verify_rows(engine, ids, anchor):
    """Host-side request rows may be recycled only after the previous KV release."""
    used: dict = {}
    rows: dict = {}
    seen = set()
    batches = observations = peak = 0
    for e in engine:
        if e["at_ns"] < anchor * 1000:
            continue
        if e["event"] == "request_kv_released" and e["rid"] in rows:
            del used[rows.pop(e["rid"])]
        elif e["event"] == "p3b_request_rows":
            rids, slots = e["request_ids"], e["host_rows"]
            require(e["valid"] is True and e["mode"] == "cpu" and len(set(rids)) == len(rids)
                    and len(set(slots)) == len(slots) == len(rids) and set(rids) <= ids,
                    "Invalid forward request rows")
            for rid, slot in zip(rids, slots, strict=True):
                require(type(slot) is int and 0 <= slot < e["extent"]
                        and used.setdefault(slot, rid) == rid and rows.setdefault(rid, slot) == slot,
                        "Aliased or changed request row before release")
            seen.update(rids)
            batches += 1
            observations += len(rids)
            peak = max(peak, len(used))
    require(seen == ids and not rows and not used, "Missing request rows or release")
    return dict(request_row_batches=batches, request_row_checks=observations, peak_observed_rows=peak)


def verify_lifetime(engine, ids):
    """Only an observed first admission can retire this wave's private prefix."""
    awaiting = None
    retired: dict = {}
    remaining = 0
    for event in engine:
        kind = event["event"]
        if kind == "p3b_admit" and event["rid"] in ids:
            rid = event["rid"]
            require(awaiting is None and retired.get(rid, event["sid"]) == event["sid"],
                    "Admission changed session or overtook retirement")
            if rid not in retired:
                awaiting = rid, event["sid"]
        elif kind == "p3b_retire":
            rid = event["rid"]
            require(awaiting == (rid, event["sid"]), "Unexpected or premature retirement")
            awaiting = None
            retired[rid] = event["sid"]
            remaining = event["remaining"]
            require(0 <= event["issued_pending"] <= remaining <= len(ids) - len(retired),
                    "Stale live prefix count")
        elif kind == "p3b_allocation":
            remaining = event["targets"]
            require(0 <= event["carried"] <= remaining <= len(ids) - len(retired),
                    "Allocation reintroduced a retired prefix")
    require(set(retired) == ids and len(set(retired.values())) == len(ids) and remaining == 0,
            "Unretired demand prefixes")
    return len(retired)


def verify_windows(wave, client, due, batch):
    """Check the declaration and each ordered submission. Replies can arrive out of order."""
    batched = wave["policy"] in ("Ours", "MDD-Base")
    flight = wave.get("dispatch") == "demand-v4" and wave.get("flight_limit") == 4
    sliding = batched and flight
    opening: dict | None = None
    projected: list[int] = []
    slot, last_rank, peak = 0, -1, 0
    intent: dict = {}
    windows: dict = {}
    expected: deque = deque()
    plan: dict = {}
    reply: dict = {}
    pending: dict = {}
    late = 0
    opening_release, first_refill = None, None
    for e in client:
        kind = e["event"]
        if sliding and expected:
            require(kind == ("action_submit" if intent else "read_intent"), "Interrupted sliding submission")
            if not intent:
                require(e["sid"] == expected[0][2] and e["plan_id"] == plan["plan_id"]
                        and e["at_us"] >= expected[0][3], "Sliding intent drift")
                intent = e
                continue
            require(e["kind"] == "prefetch" and e["end_token"] == intent["end_token"]
                    and e["at_us"] >= intent["at_us"], "Sliding intent mismatch")
            intent = {}
        if kind == "plan":
            require(not expected, "Incomplete prefetch window")
            plan, reply = e, {}
            if sliding:
                slot, last_rank = 0, -1
                sids = plan["session_ids"]
                projected = list(plan["order"])
                if wave["policy"] == "MDD-Base":
                    if opening is None:
                        opening = {sids[j]: rank for rank, j in enumerate(projected)}
                    ranks = [opening.get(sid, len(opening)) for sid in sids]
                    projected = sorted(range(len(sids)), key=ranks.__getitem__)
        elif kind == "allocation_reply":
            require(plan and not reply and e["plan_id"] == plan["plan_id"], "Unexpected allocation reply")
            reply = e
        elif kind == "window_submit":
            msg, at = e["batch_message_id"], e["decision_us"]
            require(batched and plan and reply and not expected and (sliding or not pending) and msg and msg not in windows
                    and plan["plan_id"] == e["plan_id"] and reply["at_us"] <= at <= e["at_us"]
                    and e["page_us"] == wave["page_us"], "Unexpected prefetch window")
            selected, skipped, fallback = e["selected"], e["skipped_indices"], e["fallback"]
            positions = {j: k for k, j in enumerate(plan["order"])}
            indices = selected + skipped
            require(type(e["size"]) is int and 1 <= len(selected) == e["size"] <= e["limit"] == 4
                    and len(skipped) == e["skipped"] and len(set(indices)) == len(indices)
                    and all(type(i) is int and i in positions for i in indices)
                    and len({plan["session_ids"][i] for i in selected}) == len(selected)
                    and all(sorted(group, key=positions.__getitem__) == group for group in (selected, skipped))
                    and type(fallback) is bool and (not fallback or len(selected) == 1)
                    and e["reason"] == ("estimated_late" if skipped or fallback else ""),
                    "Invalid prefetch selection")
            if sliding:
                require(len(selected) == 1 and not skipped and e.get("full_order") == projected
                        and all(type(i) is int for i in e["full_order"])
                        and type(e.get("slot")) is int and e["slot"] == slot
                        and projected.index(selected[0]) > last_rank, "Sliding order or slot drift")
                slot += 1
                last_rank = projected.index(selected[0])
            pages = 0
            for j in sorted(indices, key=positions.__getitem__):
                sid = plan["session_ids"][j]
                n, hot, _, _ = plan["jobs"][j]
                count = min(n - hot, batch or n)
                require(count > 0 and at < due[sid]
                        and plan["snapshot_us"] + plan["delay"][j] <= at + (0 if sliding else 1000),
                        "Ineligible prefetch candidate")
                misses = at + (pages + count) * wave["page_us"] > due[sid]
                require(misses == (fallback or j in skipped), "Incorrect prefetch deadline classification")
                if j in selected:
                    key = str(len(expected))
                    expected.append((msg, key, sid, e["at_us"]))
                    if not fallback:
                        pages += count
            require((not fallback or not skipped or positions[selected[0]] < positions[skipped[0]])
                    and (len(selected) < 4 or not skipped or positions[skipped[-1]] < positions[selected[-1]]),
                    "Invalid fallback or skipped suffix")
            windows[msg] = e
            if not sliding:
                reply = {}
        elif kind == "action_submit" and e["kind"] == "prefetch":
            require(e["message_id"] not in pending, "Duplicate pending prefetch")
            if sliding:
                require(len(pending) < 4 and all(r["sid"] != e["sid"] for r in pending.values()),
                        "Exceeded sliding limit or duplicated session")
                if plan["plan_id"] == 1 and slot == 5 and opening_release is not None:
                    first_refill = e["at_us"] - opening_release
                    require(first_refill >= 0, "Refill before a terminal receipt")
            pending[e["message_id"]] = e
            peak = max(peak, len(pending))
            if not batched:
                require(e.get("batch_message_id") is None, "Unexpected batched FIFO hint")
                if flight:
                    require(wave["policy"] != "A" and len(pending) == 1, "Unexpected or overlapping FIFO hint")
                continue
            require(expected, "Undeclared prefetch submission")
            msg, key, sid, submitted = expected.popleft()
            require(e.get("batch_message_id") == msg and e.get("action_id") == key
                    and e["message_id"] == f"{msg}.{key}" and e["sid"] == sid and e["at_us"] >= submitted,
                    "Prefetch submission differs from window")
            # A return may race publication after choose() has already committed the hint.
            late += e["at_us"] >= due[sid]
        elif kind == "action_end" and e["kind"] == "prefetch":
            request = pending.pop(e["message_id"], {})
            require(request and not expected and all(e.get(k) == request.get(k)
                    for k in ("sid", "action_id", "batch_message_id")), "Unmatched prefetch reply")
            if flight:
                require(e["at_us"] >= request["at_us"] and e["update"].get("quiescent") is True
                        and e["update"]["status"] not in {"received", "queued", "accepted", "running", "cancelling"},
                        "Nonterminal prefetch reply")
                if sliding and plan["plan_id"] == 1 and slot == 4 and len(pending) == 3:
                    opening_release = e["at_us"]
            if e["update"]["status"] == "completed":
                require(full_host(e, request["end_token"]), "Completed prefetch lacks full host coverage")
    require(not expected and not pending, "Incomplete prefetch window")
    wave["window_submitted_at_or_after_due"] = late
    if wave.get("flight_limit") == 4:
        wave["peak_hints"] = peak
        wave["opening_refill_us"] = first_refill
    return list(windows.values())


def audit(wave, client, engine, pool, *, batch=16):
    page = 64
    due = {e["sid"]: e["due_us"] for e in client if e["event"] == "tool_wait"}
    requests = {e["sid"]: e["actual_lcp_pages"] for e in client if e["event"] == "request"}
    if wave["dispatch"] == "demand-v4":
        ids = {e["rid"] for e in client if e["event"] == "request"}
        wave["retired"] = verify_lifetime(engine, ids)
        require(wave["inference_queue_count"] == 0 and wave["control_queue_count"] == 0,
                "Client queue affected the timed wave")
    plans = [e for e in client if e["event"] == "plan"]
    replies = [e for e in client if e["event"] == "allocation_reply"]
    commits = [e for e in engine if e["event"] == "p3b_allocation"]
    require(len(plans) == len(replies) == len(commits) and not wave["control_exceptions"],
            "Missing owner reply or control exception")
    windows = verify_windows(wave, client, due, batch)
    for i, (p, reply, commit) in enumerate(zip(plans, replies, commits), 1):
        require(all(e["plan_id"] == i for e in (p, reply, commit)), "Stale allocation")
        t = commit["applied_us"]
        require(p["at_us"] <= t == reply["applied_us"] <= reply["at_us"], "Invalid owner clock")
        if wave["dispatch"] == "demand-v4":
            require(all(commit[k] == reply[k] for k in ("targets", "carried")), "Allocation reply drift")
        keeps = p["projection"]["priority"] if p["projection"] else p["keep"]
        active = pages = 0
        for sid, job, keep in zip(p["session_ids"], p["jobs"], keeps, strict=True):
            require(0 <= keep <= job[1] and job[2] == max(0, due[sid] - p["snapshot_us"]),
                    "Unexpected protection or deadline")
            if t < due[sid]:
                active += 1
                pages += requests[sid] - job[0] + keep if keep else 0
        require(all(r["active"] == active and r["keep_pages"] == pages <= pool for r in (reply, commit)),
                "Owner prefix count drift")
    drops = [e for e in engine if e["event"] == "p3b_host_evict"]
    for e in drops:
        shortfall = e["requested_pages"]
        if e["kind"] in ("demand", "prefetch"):
            shortfall = max(0, shortfall - e["free_before"])
        require(e["kind"] in ("demand", "prefetch", "other") and e["free_before"] >= 0
                and 0 <= e["shortfall_pages"] <= shortfall and 0 <= e["cuts"] <= len(e["victims"])
                and e["fallback"] == bool(e["protected_pages"] and e["kind"] == "demand"),
                "Invalid eviction accounting")
        total = sum(v["end_token"] - v["start_token"] for v in e["victims"])
        require(total == page * e["freed_pages"] and 0 <= e["freed_pages"] <= e["shortfall_pages"]
                and e["free_before"] + e["freed_pages"] == e["free_after"] <= pool
                and all(0 <= v["start_token"] < v["end_token"] and not v["start_token"] % page
                        and not v["end_token"] % page and 0 <= v["predecessor_pages"] <= v["protected_pages"]
                        <= (v["end_token"] - v["start_token"]) // page for v in e["victims"]), "Invalid FULL release")
        ends: dict = {}
        for v in sorted(e["victims"], key=lambda v: v["start_token"]):
            require(ends.get(v["sid"], 0) <= v["start_token"], "Duplicate FULL release")
            ends[v["sid"]] = v["end_token"]
        require(e["denied"] == (e["strict"] and e["freed_pages"] < e["shortfall_pages"])
                and (not e["denied"] or not e["freed_pages"]), "Non-atomic rejection")
        require(not e["strict"] or (e["kind"] == "prefetch" and not e["protected_pages"]),
                "Speculation violated a protected prefix")
        require(sum(v["protected_pages"] for v in e["victims"]) == e["protected_pages"]
                and sum(v["predecessor_pages"] for v in e["victims"]) == e["predecessor_pages"]
                and 0 <= e["predecessor_pages"] <= e["protected_pages"] <= e["freed_pages"],
                "Eviction victim counts do not reconcile")
    demand = [e for e in drops if e["kind"] == "demand"]
    wave.update(owner_commits=len(commits), first_cap=plans[0]["planning_cap"] if plans else None,
                demand_evictions=len(demand), ranked_demand_evictions=sum(e["rank"] is not None for e in demand),
                first_keep_pages=commits[0]["keep_pages"] if commits else None,
                windows=len(windows), largest_window=max((w["size"] for w in windows), default=0),
                late_skips=sum(w["skipped"] for w in windows), eviction_calls=len(drops),
                cuts=sum(e["cuts"] for e in drops), freed_pages=sum(e["freed_pages"] for e in drops),
                denied_hints=sum(e["denied"] for e in drops), demand_fallbacks=sum(e["fallback"] for e in drops),
                protected_losses=sum(e["protected_pages"] for e in drops),
                early_losses=sum(e["predecessor_pages"] for e in drops),
                prefetch_protected_losses=sum(e["protected_pages"] for e in drops if e["kind"] == "prefetch"))
