"""Reconcile bounded backfill with native queue, gate and first-admission events."""
from p3b_scale.demand.verify_owner import require


def audit_queue(engine, anchor):
    queued: set[str] = set()
    retired: set[str] = set()
    pages = {"demand": 0, "prefetch": 0, "other": 0}
    for e in engine:
        if e["at_ns"] < anchor * 1000:
            continue
        if e["event"] == "p3b_enqueue" and e["sid"] not in retired:
            queued.add(e["sid"])
        elif e["event"] == "p3b_retire":
            require(e["sid"] in queued, "Unmatched queue retirement")
            queued.remove(e["sid"])
            retired.add(e["sid"])
        elif e["event"] == "p3b_host_evict":
            require(e["waiting"] == len(queued), "Incorrect pending queue size")
            if e["kind"] == "prefetch" and queued:
                require(e["strict"], "Unguarded prefetch")
            for v in e["victims"]:
                require(v["queued"] is (v["sid"] in queued), "Incorrect queue label")
                if v["queued"]:
                    require(e["kind"] != "prefetch", "Waiter evicted by prefetch")
                    pages[e["kind"]] += (v["end_token"] - v["start_token"]) // 64
    require(not queued and retired, "Incomplete queue trace")
    return dict(queue_guard=True, queue_demand_pages=pages["demand"], queue_other_pages=pages["other"],
                queue_prefetch_pages=pages["prefetch"])


def audit_device(engine):
    """Only the native release tracker counts. Never credit the host allocator."""
    owner, = (e["pid"] for e in engine if e["event"] == "p3b_dispatch_ready")
    retired: set[str] = set()
    freed = {True: 0, False: 0}
    pending = None
    walks = 0
    for e in engine:
        kind = e["event"]
        if kind == "p3b_retire":
            retired.add(e["sid"])
        if kind not in {"p3b_device_pick", "p3b_device_release"}:
            continue
        require(e["pid"] == owner, "Device decision outside scheduler")
        if kind == "p3b_device_pick":
            require(pending is None and e["retired"] is (e["sid"] in retired)
                    and e["bypassed"] is False, "Invalid device retirement or priority")
            pending = e
        else:
            require(pending is not None and e["node"] == pending["node"] and type(e["tokens"]) is int
                    and e["tokens"] > 0 and e["tokens"] % 64 == 0, "Unmatched device release")
            freed[pending["retired"]] += e["tokens"] // 64
            pending = None
            walks += 1
    require(walks and pending is None, "Missing device release trace")
    return dict(device_retire=True, device_releases=walks, device_retired_pages=freed[True],
                device_live_pages=freed[False])


def audit_fit(engine, anchor, ids, *, coordinated=False, footprints=None):
    owner, = (e["pid"] for e in engine if e["event"] == "p3b_dispatch_ready")
    waiting: set[str] = set()
    hints: dict[str, bool | None] = {}
    gate: dict[str, bool] = {}
    tried: set[str] = set()
    outstanding: set[str] = set()
    pending = rejected = None
    scans = full = peak = eligible = rejects = attempted = successes = withdrawals = 0
    packs = changes = yields = mixed = 0
    ages: dict[str, int] = {}
    ranks = {}
    for e in engine:
        if e["at_ns"] < anchor * 1000:
            continue
        kind = e["event"]
        if kind.startswith("p3b_fit_"):
            require(e["pid"] == owner, "Backfill outside scheduler")
        if kind == "p3b_enqueue":
            waiting.add(e["rid"])
        elif kind == "p3b_gate":
            gate[e["rid"]] = e["ready"]
        elif kind == "p3b_admit":
            rid = e["rid"]
            waiting.remove(rid)
            hints.pop(rid, None)
            outstanding.discard(rid)
            gate.pop(rid, None)
        elif kind == "p3b_fit_scan":
            require(pending is None and not outstanding and len(waiting) == e["queued"]
                    and waiting <= ids and type(e["full"]) is bool, "Invalid backfill queue")
            rejected = None
            scans += 1
            for rid, value in e["changes"]:
                require(rid in waiting and (value is None or type(value) is bool), "Invalid storage hint")
                withdrawals += hints.get(rid) is True and value is not True
                hints[rid] = value
            require(hints.keys() == waiting and sum(v is True for v in hints.values()) == e["ready"],
                    "Backfill hint counts diverged")
            if e["full"]:
                full += 1
                peak = max(peak, e["ready"])
        elif kind == "p3b_fit_pack":
            rids, tokens = e["rids"], e["tokens"]
            require(coordinated and footprints and rids and len(set(rids)) == len(rids)
                    and all(hints.get(rid) is True for rid in rids)
                    and tokens == [footprints[rid] for rid in rids], "Invalid ready set or token cost")
            ages = {rid: ages.get(rid, -1) + 1 for rid in rids}
            order = sorted(range(len(rids)), key=lambda i: tokens[i] - 64 * ages[rids[i]])
            require(list(ages.values()) == e["ages"] and order == e["order"], "Ready pack diverged")
            packs += 1
            changes += order != list(range(len(rids)))
        elif kind == "p3b_rank" and "global_plan" in e:
            plan = e["global_plan"]
            require(("yielded" in plan) == coordinated, "Read yield protocol drift")
            ranks[e["epoch"]] = plan
            yields += bool(plan.get("yielded"))
        elif kind == "p3b_issue" and e["epoch"] in ranks:
            mixed += bool(e["speculative"] and any(ranks[e["epoch"]]["demand"]))
        elif kind == "p3b_fit_reject":
            require(e["rid"] in waiting and gate.get(e["rid"]) is True and e["running"] + e["selected"] > 0,
                    "Rejection without ready candidate or active work")
            rejects += 1
            eligible += e["can_try"]
            rejected = e["rid"] if e["can_try"] else None
        elif kind == "p3b_fit_offer":
            rid = e["candidate"]
            require(rejected == e["blocker"] and rejected not in tried and pending is None
                    and rid in waiting and rid != rejected and 0 < e["candidate_tokens"] < e["blocked_tokens"],
                    "Ineligible or repeated backfill")
            if footprints is not None:
                require(footprints[rid] == e["candidate_tokens"] and footprints[e["blocker"]] == e["blocked_tokens"],
                        "Backfill token cost changed")
            tried.add(e["blocker"])
            attempted += 1
            pending = rid
        elif kind == "p3b_fit_result":
            require(pending is not None and pending == e["candidate"] and type(e["accepted"]) is bool,
                    "Unmatched backfill result")
            if e["accepted"]:
                require(gate.get(e["candidate"]) is True, "Backfill bypassed native gate")
                outstanding.add(e["candidate"])
                successes += 1
            pending = None
    require(scans and not waiting and pending is None and not outstanding, "Incomplete backfill lifecycle")
    require(not coordinated or packs > 0, "Missing ready pack trace")
    return dict(fit_admission=True, fit_scans=scans, fit_full_scans=full, fit_peak_ready_full=peak,
                coordinated=coordinated, fit_packs=packs, fit_pack_changes=changes,
                fit_yields=yields, fit_mixed_prefetch=mixed,
                fit_rejections=rejects, fit_budget_available=eligible, fit_attempts=attempted,
                fit_admitted=successes, fit_withdrawals=withdrawals)
