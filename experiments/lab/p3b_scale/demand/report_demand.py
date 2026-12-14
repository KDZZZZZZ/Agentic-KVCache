"""Replay demand decisions and reconcile them with actual HiCache reads and admissions.

Times are microseconds relative to the measured wave. Blocked intervals run
from the first negative gate observation to the next positive observation.
They include polling delay. A submitted operation may be cancelled before I/O.
"""
import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent))
from p3b_scale import effective, report  # noqa: E402

check = report.verify
FIFO = {"A", "TripleKV-Oracle", "CacheWise"}


def demand_order(policy):
    # CacheWise is an external controller over the unmodified native FIFO.
    return "A" if policy == "CacheWise" else policy


def cache_salt(namespace, sid):
    """Mirror the pinned single-owner SGLang key_namespace.encode_cache_salt."""
    payload = json.dumps(["sglang.kv.weight.v1", namespace, sid], separators=(",", ":"), ensure_ascii=False)
    return sha256(payload.encode()).hexdigest()


def peak(intervals):
    """Count concurrent requests over half-open intervals, closing ties first."""
    count = maximum = 0
    for _, change in sorted((t, d) for a, b in intervals if a < b for t, d in ((a, 1), (b, -1))):
        count += change
        maximum = max(maximum, count)
    return maximum


def lifecycle(request, events, anchor, *, queued_intervals=None, blocked_intervals=None):
    """Pair each enqueue with one fresh admission, including requeues."""
    entry = ready = None
    previous = request["sent_us"] * 1000
    queued = blocked = cycles = observations = after_ready = 0
    first = first_gate = first_check = None
    first_blocked = ready_gaps = 0
    for e in events:
        check(e["sid"] == request["sid"], "Request/session mismatch")
        if e["event"] == "p3b_enqueue":
            check(entry is None, "Duplicate enqueue")
            stamp = entry = e["entry_ns"]
            first = entry if first is None else first
            ready = None
        elif e["event"] == "p3b_gate":
            stamp = e["observed_ns"]
            check(entry is not None and type(e["ready"]) is bool and ready != e["ready"],
                  "Unexpected gate transition")
            if first_check is None:
                first_check = stamp
            elif cycles == 0 and ready:
                # A previous ready verdict was withdrawn before admission.
                ready_gaps += stamp - previous
            if ready is False:
                blocked += stamp - previous
                if blocked_intervals is not None:
                    blocked_intervals.append((previous, stamp))
            ready = e["ready"]
            observations += 1
        else:
            stamp = e["admit_ns"]
            check(entry is not None and ready is True, "Admission before ready")
            if cycles == 0:
                first_gate = previous
                first_blocked = blocked
            queued += stamp - entry
            after_ready += stamp - previous
            if queued_intervals is not None:
                queued_intervals.append((entry, stamp))
            cycles += 1
            entry = None
        check(previous <= stamp < (request["last_us"] + 1) * 1000, "Invalid engine timestamp")
        previous = stamp
    if not cycles or entry is not None or first is None or first_gate is None or first_check is None:
        raise ValueError("Incomplete request lifecycle")
    check(first_check + first_blocked + ready_gaps == first_gate, "Unbalanced first admission clock")
    return dict(admissions=cycles, gate_observations=observations,
                first_check_us=first_check / 1000 - anchor, first_cycle_blocked_us=first_blocked / 1000,
                first_cycle_ready_gaps_us=ready_gaps / 1000,
                gate_before_first_admit_us=first_gate / 1000 - anchor,
                first_enqueue_us=first / 1000 - anchor, last_admit_us=previous / 1000 - anchor,
                enqueue_admit_us=queued / 1000, gate_blocked_us=blocked / 1000,
                queue_other_us=(queued - blocked) / 1000, after_ready_us=after_ready / 1000)


def replay(rank, policy, delta):
    if "global_plan" in rank:
        from p3b_scale.demand import check_global
        return check_global.replay(rank, policy, delta, report.methods.decide)
    ids, jobs, order = rank["ids"], rank["jobs"], rank["order"]
    fifo = list(range(len(ids)))
    check(len(set(ids)) == len(ids) == len(jobs) == len(rank["sids"]) >= 2
          and sorted(order) == fifo and rank["policy"] == demand_order(policy) and rank["delta"] == delta
          and rank["capacity"] > 0 and rank["elapsed_ns"] >= 0
          and all(n > hot >= 0 and due == 0 and use >= 0 for n, hot, due, use in jobs),
          "Invalid demand snapshot")
    check(set(rank["residual_only"]) <= set(ids), "Unknown residual-only operation")
    decisions = {name: report.methods.decide(name, list(map(tuple, jobs)), rank["capacity"], delta)
                 for name in ("Ours", "MDD-Base")}
    orders = {name: list(p.order) for name, p in decisions.items()}
    expected = fifo if policy in FIFO else orders[policy]
    check(order == expected, "Demand decision diverged from P1")
    if "keep" in rank:
        expected_keep = [0] * len(order) if policy in FIFO else list(decisions[policy].keep)
        check(rank["keep"] == expected_keep and rank["ordered_sids"] == [rank["sids"][j] for j in order],
              "Demand retention diverged from P1")
    ours, mdd = orders["Ours"], orders["MDD-Base"]
    return dict(ours_order=json.dumps(ours), mdd_order=json.dumps(mdd),
                ours_mdd_head_diff=ours[0] != mdd[0], ours_mdd_order_diff=ours != mdd,
                has_hot=any(j[1] > 0 for j in jobs), has_residual_only=bool(rank["residual_only"]),
                over_capacity=sum(j[0] for j in jobs) > rank["capacity"])


def audit_io(events, requests, index, policy, delta, anchor):
    ranks: dict = {}
    comparisons = {}
    issues: dict = {}
    batches, issued = defaultdict(list), defaultdict(list)
    epoch = 0
    for e in events:
        kind = e["event"]
        if kind == "p3b_rank":
            comparisons[e["epoch"]] = replay(e, policy, delta)
            check(e["epoch"] == epoch + 1 and set(e["sids"]) <= index.keys()
                  and issues.keys().isdisjoint(e["ids"]), "Invalid rank epoch or membership")
            epoch = e["epoch"]
            ranks[epoch] = e
        elif kind == "p3b_issue":
            op, sid = e["op_id"], e["sid"]
            check(op not in issues and sid in index and e["pages"] > 0 and type(e["speculative"]) is bool,
                  "Invalid issue")
            demand = e["demand_rids"]
            check(e["speculative"] == (not demand)
                  and all(rid in requests and requests[rid]["sid"] == sid for rid in demand),
                  "Demand request/session mismatch")
            if e["epoch"]:
                check(e["epoch"] == epoch and epoch in ranks, "Unmatched ranked issue")
                rank = ranks[epoch]
                i = rank["ids"].index(op)
                demand_flag = rank["global_plan"]["demand"][i] if "global_plan" in rank else True
                check(demand_flag != e["speculative"], "Demand status changed within the allocation pass")
                check(rank["sids"][i] == sid and e["pages"] <= rank["jobs"][i][0] - rank["jobs"][i][1],
                      "Rank/issue session or page drift")
                issued[epoch].append(i)
            issues[op] = e
        elif kind == "p3b_read":
            batches[e["op_id"]].append(e)
    check(batches.keys() <= issues.keys(), "Read without issue")
    for k, rank in ranks.items():
        selected = set(issued[k])
        check(issued[k] == [i for i in rank["order"] if i in selected], "Issue order drift")
    files = sorted(e["at_ns"] for e in events if e["event"] == "file_read")
    reads = []
    candidates = {op for r in ranks.values() for op in r["ids"]}
    previous_end = 0
    for op, e in issues.items():
        parts = sorted(batches[op], key=lambda b: b["offset_pages"])
        if parts:
            check(parts[0]["start_ns"] >= previous_end, "Physical reads overlap or diverge from issue order")
            previous_end = parts[-1]["end_ns"]
        pages = completed = duration = file_reads = 0
        previous = e["at_ns"]
        for b in parts:
            check(b["rid"] == e["rid"] and b["sid"] == e["sid"] and b["offset_pages"] == pages
                  and 0 <= b["completed"] <= b["pages"] and b["pages"] > 0
                  and b["end_ns"] >= b["start_ns"] >= previous, "Invalid transfer batch")
            previous = b["end_ns"]
            hits = bisect_right(files, previous) - bisect_left(files, b["start_ns"])
            check(b["completed"] <= hits <= b["pages"], "File reads disagree with transfer batch")
            file_reads += hits
            pages += b["pages"]
            completed += b["completed"]
            duration += b["end_ns"] - b["start_ns"]
        check(pages <= e["pages"], "Transferred beyond issued range")
        reads.append(dict(session=index[e["sid"]], op_id=op, epoch=e["epoch"],
                          ranked_before_issue=op in candidates,
                          speculative=e["speculative"], demand_rids=len(e["demand_rids"]),
                          issue_us=e["at_ns"] / 1000 - anchor, issued_pages=e["pages"],
                          batches=len(parts), read_pages=pages, completed_pages=completed, file_reads=file_reads,
                          start_us=parts[0]["start_ns"] / 1000 - anchor if parts else None,
                          end_us=parts[-1]["end_ns"] / 1000 - anchor if parts else None,
                          transfer_us=duration / 1000))
    check(sum(r["file_reads"] for r in reads) == len(files), "Unattributed or duplicated file reads")
    decisions = []
    for k, rank in ranks.items():
        actual, order = issued[k], rank["order"]
        head = actual[0] if actual else None
        physical = sorted((b["start_ns"], i) for i in actual for b in batches[rank["ids"][i]]
                          if b["offset_pages"] == 0)
        read_head = physical[0][1] if physical else None
        decisions.append(dict(epoch=k, candidates=len(order), elapsed_us=rank["elapsed_ns"] / 1000,
                              jobs=json.dumps(rank["jobs"]), capacity=rank["capacity"], delta=rank["delta"],
                              ids=json.dumps(rank["ids"]), order=json.dumps(order), issued=json.dumps(actual),
                              reordered=order != sorted(order), planned_head_changed=order[0] != 0,
                              issue_head=head, read_head=read_head,
                              skipped_head=head is not None and head != order[0],
                              issue_head_changed=head is not None and head != 0,
                              applied_head=head == order[0] != 0,
                              read_head_applied=read_head == order[0] != 0,
                              **comparisons[k]))
    return reads, decisions


def global_reference(client, namespace, delta):
    plan = next((e for e in client if e["event"] == "plan"), None)
    if not plan:
        raise ValueError("No opening plan")
    baseline = report.methods.decide("MDD-Base", list(map(tuple, plan["jobs"])), plan["planning_cap"], delta)
    return [cache_salt(namespace, plan["session_ids"][i]) for i in baseline.order]


def audit_retirement(events, client, namespace, guarded):
    """Distinguish new post-admission speculation from reads already committed."""
    retired, blocked, used = set(), {}, set()
    stale = pages = 0
    for event in events:
        kind = event["event"]
        if kind == "p3b_retire":
            retired.add(event["sid"])
        if kind in ("p3b_issue", "p3b_read", "p3b_host_evict"):
            used.add(event.get("op_id"))
        if kind == "p3b_issue" and event["speculative"] and event["sid"] in retired:
            stale += 1
            pages += event["pages"]
        if kind == "p3b_obsolete":
            check(guarded and event["sid"] in retired and event["op_id"] not in blocked
                  and event["pages"] > 0, "Invalid retirement decision")
            blocked[event["op_id"]] = event
    check(not guarded or not stale, "Pure hint issued after admission")
    check(used.isdisjoint(blocked), "Discarded hint still allocated or transferred")
    deferred = [cache_salt(namespace, e["sid"]) for e in client if e["event"] == "action_end"
                and e["kind"] == "prefetch" and e["update"].get("code") == "retired_prefix"
                and e["update"]["status"] == "deferred" and e["update"]["quiescent"]]
    check(sorted(deferred) == sorted(e["sid"] for e in blocked.values()), "Missing retired-hint terminal")
    return dict(retired_guard=guarded, obsolete_issues=stale, obsolete_pages=pages,
                obsolete_blocked=len(blocked), obsolete_blocked_pages=sum(e["pages"] for e in blocked.values()))


def audit(client, engine, wave, sessions, capacity):
    waits = [e for e in client if e["event"] == "tool_wait"]
    anchor, = {w["start_us"] for w in waits}
    namespace, = (e["context"]["namespace"] for e in client if e["event"] == "discovery")
    index = {cache_salt(namespace, w["sid"]): i for i, w in enumerate(waits)}
    requests = {r["rid"]: dict(r, sid=cache_salt(namespace, r["sid"])) for r in client if r["event"] == "request"}
    check(len(requests) == len(index) == wave["n"] == len(sessions)
          and {r["sid"] for r in requests.values()} == index.keys(), "Missing request IDs")
    startup = [e for e in engine if e["event"] == "p3b_dispatch_ready"]
    check(len(startup) == 1, "Missing or duplicate dispatch startup")
    ready = startup[0]
    policy = wave["policy"]
    check(ready["policy"] == demand_order(policy) and ready["at_ns"] <= anchor * 1000, "Dispatch startup mismatch")
    events = [dict(e, global_plan=e["global_plan"].copy()) if "global_plan" in e else e
              for e in engine if e["at_ns"] >= anchor * 1000]
    combined = ready.get("global_mode", False) and policy not in FIFO
    flight = wave.get("flight_limit") == 4
    if flight:
        check(ready.get("threshold") == effective.PAGE, "Expected a one-page native read threshold")
        wave["threshold_tokens"] = ready["threshold"]
        wave.update(audit_retirement(events, client, namespace, ready.get("retired_guard", False)))
    baseline = global_reference(client, namespace, wave["page_us"]) if combined else []
    deadlines = {cache_salt(namespace, e["sid"]): e.get("due_us") for e in waits}
    retired: set = set()
    queued: set = set()
    by_request = defaultdict(list)
    changes = heads = skips = observed = applied = 0
    pending = None
    for e in events:
        kind = e["event"]
        if kind in {"p3b_enqueue", "p3b_gate", "p3b_admit", "p3b_admission_order",
                    "p3b_retire", "p3b_allocation", "p3b_host_evict", "p3b_rank_skip",
                    "p3b_issue", "p3b_read", "p3b_rank", "p3b_obsolete", "file_read"}:
            check(e.get("pid") == ready.get("pid"), "Multiple engine owners")
        if kind in {"p3b_enqueue", "p3b_gate", "p3b_admit"}:
            check(e["rid"] in requests, "Unexpected timed request")
            by_request[e["rid"]].append(e)
            if kind == "p3b_enqueue":
                queued.add(e["sid"])
            # Count the first admitted member of the latest reordered subset
            # only. A newer order supersedes any previously unobserved change.
            if kind == "p3b_admit" and pending and e["rid"] in pending[0]:
                observed += 1
                applied += pending[0][0] != pending[1][0] == e["rid"]
                pending = None
        elif kind == "p3b_admission_order":
            before, after = e["before"], e["after"]
            check(policy not in FIFO and e["policy"] == policy and before != after
                  and sorted(before) == sorted(after) and set(before) <= requests.keys()
                  and len(set(before)) == len(before), "Invalid admission permutation")
            changes += 1
            heads += before[0] != after[0]
            pending = before, after
        elif kind == "p3b_retire":
            retired.add(e["sid"])
        elif kind == "p3b_rank":
            use = json.loads(wave["service_us_by_bucket"])[0]
            expected = capacity
            check(combined == ("global_plan" in e), "Wrong candidate set protocol")
            if combined:
                whole = e["global_plan"]
                check(flight == ("reclaimable" in e), "Wrong host accounting protocol")
                if flight:
                    check({sid for sid, _, _ in e["retired_leaves"]} <= retired
                          and set(e["inactive"]) <= queued - retired
                          and set(e["inactive"]).isdisjoint(whole["sids"]),
                          "Retired credit or inactive request outside its lifetime")
                when = whole["snapshot_us"]
                check(whole["initial"] == (baseline if policy == "MDD-Base" else [])
                      and anchor <= when <= e["at_ns"] // 1000 and e["pool"] == capacity
                      and set(whole["sids"]).isdisjoint(retired)
                      and [index[s] for s in whole["sids"]] == sorted(index[s] for s in whole["sids"])
                      and all(t == use and d == max(0, deadlines[s] - when)
                              for s, (_, _, d, t) in zip(whole["sids"], whole["jobs"], strict=True)),
                      "Opening order, deadline or session drift")
                # Supply the independent counterfactual, never a future snapshot.
                whole["initial"] = baseline
                expected = e["capacity"]
            elif wave["dispatch"] == "demand-v4":
                expected = max(max(j[0] for j in e["jobs"]), sum(j[1] for j in e["jobs"]) + e["free"])
                check(0 <= e["free"] and expected <= capacity == e["pool"] and "keep" in e,
                      "Invalid demand capacity or missing retention")
            check(e["capacity"] == expected and len(set(e["sids"])) == len(e["sids"])
                  and all(n <= capacity and t == use for n, _, _, t in e["jobs"])
                  and sum(job[1] for job in e["jobs"]) <= capacity,
                  "Demand pool/session mismatch")
        elif kind == "p3b_rank_skip":
            skips += 1
    queued_intervals: list = []
    blocked_intervals: list = []
    for rid, request in requests.items():
        session = sessions[index[request["sid"]]]
        session.update(lifecycle(request, by_request[rid], anchor, queued_intervals=queued_intervals,
                                 blocked_intervals=blocked_intervals), series="demand")
    reads, ranks = audit_io(events, requests, index, policy, wave["page_us"], anchor)
    for s in sessions:
        own = [row for row in reads if row["session"] == s["session"]]
        s.update(issues=len(own), physical_ops=sum(bool(r["batches"]) for r in own),
                 transfer_us=sum(r["transfer_us"] for r in own),
                 completed_pages=sum(r["completed_pages"] for r in own))
    demand = sum(not r["speculative"] for r in reads)
    ranked = sum(bool(r["epoch"]) and not r["speculative"] for r in reads)
    wave.update(global_mode=combined, ranked_hints=sum(bool(r["epoch"]) and r["speculative"] for r in reads),
                mixed_snapshots=sum(r.get("future_candidates", 0) > 0 for r in ranks),
                global_head_available=sum(r.get("projected_first", False) for r in ranks),
                peak_global_candidates=max((r.get("global_candidates", 0) for r in ranks), default=0))
    wave.update(series="demand", matched_requests=len(by_request), admission_changes=changes,
                peak_queued=peak(queued_intervals), peak_gate_blocked=peak(blocked_intervals),
                admission_subsets_observed=observed, admission_subset_head_applied=applied,
                admission_subset_head_changes=heads, rank_skips=skips, rank_epochs=len(ranks),
                rank_elapsed_us=sum(d["elapsed_us"] for d in ranks),
                peak_candidates=max((d["candidates"] for d in ranks), default=0),
                epochs_with_issue=sum(d["issue_head"] is not None for d in ranks),
                epochs_with_read=sum(d["read_head"] is not None for d in ranks),
                issues=len(reads), demand_issues=demand, ranked_issues=ranked,
                previously_ranked_unranked_issues=sum(r["ranked_before_issue"] and not r["epoch"] for r in reads),
                evict_elapsed_us=sum(e["elapsed_ns"] for e in events if e["event"] == "p3b_host_evict") / 1000,
                ranked_demand_pct=100 * ranked / demand if demand else None,
                demand_sessions=len({r["session"] for r in reads if not r["speculative"]}),
                ranked_sessions=len({r["session"] for r in reads if r["epoch"]}),
                issues_without_read=sum(not r["batches"] for r in reads),
                partial_reads=sum(0 < r["batches"] and r["completed_pages"] < r["issued_pages"] for r in reads))
    for key in ("ours_mdd_head_diff", "ours_mdd_order_diff", "has_hot", "has_residual_only",
                "over_capacity", "reordered", "planned_head_changed", "skipped_head", "issue_head_changed",
                "applied_head", "read_head_applied"):
        wave[key] = sum(d[key] for d in ranks)
    for key in ("admissions", "enqueue_admit_us", "gate_blocked_us", "queue_other_us", "after_ready_us"):
        wave["sum_" + key] = sum(s[key] for s in sessions)
    for key in ("batches", "issued_pages", "read_pages", "completed_pages", "file_reads", "transfer_us"):
        wave["sum_" + key] = sum(r[key] for r in reads)
    return reads, ranks


def check_backend(design, wave, client, engine):
    """A native replay must identify the same loaded library and reproduce P1."""
    rust = design["source"].get("rust")
    startup, = (e for e in engine if e["event"] == "p3b_dispatch_ready")
    library = rust["library"] if rust else None
    check(startup.get("global_mode", False) == ("aligned" in design["source"]), "Wrong owner protocol")
    check(startup.get("retired_guard", False) == ("retired_guard" in design["source"]),
          "Wrong retirement protocol")
    native = "native_admission" in design
    check(startup.get("native_admission", False) == native == ("native_admission" in design["source"]),
          "Wrong admission protocol")
    if native:
        check(design["native_admission"] == design["source"]["native_admission"]["inputs"]["driver"]
              and wave["admission_changes"] == 0, "Unexpected admission driver or reorder")
        wave["native_admission"] = True
    fit = "fit_admission" in design
    check(startup.get("fit_admission", False) == fit == ("fit_admission" in design["source"]),
          "Wrong backfill protocol")
    coordinated = "coordinated" in design
    check(startup.get("coordinated", False) == coordinated == ("coordinated" in design["source"]),
          "Wrong coordinated protocol")
    if coordinated:
        check(fit and design["coordinated"] == design["source"]["coordinated"]["inputs"]["driver"],
              "Unexpected coordinated driver")
    device = "device_retire" in design
    check(startup.get("device_retire", False) == device == ("device_retire" in design["source"]),
          "Wrong device retirement protocol")
    if device:
        from p3b_scale.demand.check_fit import audit_device
        check(coordinated and design["device_retire"] == design["source"]["device_retire"]["inputs"]["driver"],
              "Unexpected device retirement driver")
        wave.update(audit_device(engine))
    if fit:
        from p3b_scale.demand.check_fit import audit_fit
        check(not native and design["fit_admission"] == design["source"]["fit_admission"]["inputs"]["driver"],
              "Unexpected backfill driver")
        anchor, = {e["start_us"] for e in client if e["event"] == "tool_wait"}
        costs = {e["rid"]: e["input_tokens"] + e["output_tokens"] for e in client if e["event"] == "request"}
        wave.update(audit_fit(engine, anchor, set(costs), coordinated=coordinated, footprints=costs))
    check(startup.get("rust_sha256") == library, "Owner planner binary mismatch")
    backend = "rust" if rust and wave["policy"] not in FIFO else "python"
    check(all(e.get("planner", "python") == backend for e in client if e["event"] == "plan"),
          "Client planner mismatch")
    check(all(design[k] == wave[k] for k in ("inference_limit", "control_limit", "aiohttp_version")),
          "Client runtime differs from design")
    check(wave["p1_status"] in ("verified", "native"), "Planner was not independently replayed")
    wave.update(planner_backend=backend, rust_sha256=library)


def io_metrics(wave, client, engine, status):
    """Logical HiCache traffic, separate from WSL process-wide accounting."""
    anchor, = {e["start_us"] * 1000 for e in client if e["event"] == "tool_wait"}
    prime, = (e for e in client if e["event"] == "cache_preparation")
    page, = (e["pool"]["page_bytes"] for e in client if e["event"] == "discovery")
    files = [e for e in engine if e["event"] == "file_read" and e["at_ns"] >= anchor]
    times = [(e["at_ns"] - e["start_ns"]) / 1000 for e in files]
    check(len(files) == wave["sum_file_reads"] and all(t >= 0 for t in times)
          and all(e["logical_bytes"] == page for e in files), "File I/O counter drift")
    total = sum(times)
    wave.update(prime_files=prime["files"], prime_logical_bytes=prime["logical_bytes"],
                file_logical_read_bytes=page * len(files), sum_file_read_us=round(total, 3),
                file_read_mib_s=page * len(files) * 1e6 / total / 2**20 if total else None,
                process_read_bytes_after_prime=status.get("process_read_bytes_after_prime"),
                process_read_bytes=status.get("process_read_bytes"),
                process_write_bytes_after_prime=status.get("process_write_bytes_after_prime"))


def process_metrics(wave, record, observer, client):
    check(record["run"] == wave["run_id"] and record["observer"] == observer, "Wrong I/O observer")
    before, *polls, prime, end = record["snapshots"]
    # warm.ready invokes prepare() repeatedly while asynchronous backups drain.
    # gpu_suite.post_prime is updated at each poll. Only the last probe is the barrier.
    pending = [e for e in client if e["event"] == "warm_pending"]
    check(len(polls) == len(pending) and all(
        sample["owner"] == before["owner"] and sample["at_ns"] <= event["at_us"] * 1000 + 999
        for sample, event in zip(polls, pending, strict=True))
        and all(a["at_ns"] < b["at_ns"] for a, b in zip(record["snapshots"], record["snapshots"][1:])),
        "Invalid readiness probes")
    wave["process_prime_probes"] = len(polls) + 1
    check(before["owner"] == prime["owner"] == end["owner"] and
          before["at_ns"] < prime["at_ns"] <= min(e["start_us"] for e in client
                                                   if e["event"] == "tool_wait") * 1000
          and end["at_ns"] >= max(e["last_us"] for e in client if e["event"] == "request") * 1000,
          "I/O sampling outside barrier order")
    for phase, start, stop in (("prime", before, prime), ("after_prime", prime, end)):
        a, b = start["values"], stop["values"]
        common = a.keys() & b.keys()
        check(start["owner"] in common, "No common server process")
        wave[f"process_count_{phase}"] = len(common)
        wave[f"process_churn_{phase}"] = len(a.keys() ^ b.keys())
        for key in ("read_bytes", "write_bytes", "read_chars", "write_chars", "read_count", "write_count"):
            name = f"process_{key}_{phase}"
            total = sum(b[pid][key] - a[pid][key] for pid in common)
            check(total >= 0 and wave.get(name) in (None, total), "Process I/O mismatch")
            wave[name] = total


def collect(root):
    from p3b_scale.demand import stages
    tables: dict = {k: [] for k in ("attempts", "summary", "events", "reads", "ranks", "pairs")}
    paired: dict = defaultdict(dict)
    for attempt in sorted(root.glob("*/attempt-*")):
        path = attempt / "status.json"
        record = dict(run=attempt.parent.name, attempt=attempt.name, status="", error="")
        tables["attempts"].append(record)
        try:
            status = json.loads(path.read_text(encoding="utf8"))
            record.update(status=status["status"], error=report.attempt_error(path, status))
            if status["status"] != "finished":
                continue
            local: dict = defaultdict(dict)
            wave, sessions, _ = effective.inspect(path, "active", local)
            check(not wave["lane_error"], wave["lane_error"])
            key, name = wave["design_key"], wave["policy"]
            stats, outputs = local[key][name]
            check(stats["initial"] == "ready" and wave["dispatch"].startswith("demand-"),
                  "Missing initial ready barrier or wrong dispatch")
            check(name not in paired[key], "Duplicate completed strategy")
            client = list(report.rows(attempt / "client.jsonl"))
            engine = list(report.rows(attempt / "engine-io.jsonl"))
            wave["cachewise_plans_checked"] = 0
            wave["cachewise_victim_plans"] = 0
            design = {}
            if name == "CacheWise" or wave["dispatch"] in ("demand-v3", "demand-v4"):
                design = json.loads((attempt.parent / "design.json").read_text())
            if name == "CacheWise":
                from p3b_scale.demand.cachewise import verify_projections
                check(design["row"]["demand_order"] == demand_order(name), "CacheWise demand rule drift")
                verified = verify_projections(client, wave["page_us"], design["batch"])
                check(verified == wave["p1_checked"], "CacheWise plan count mismatch")
                wave["cachewise_plans_checked"] = verified
                wave["cachewise_victim_plans"] = sum(
                    bool(e["projection"]["dropped"]) for e in client if e["event"] == "plan")
            if "flight_limit" in design:
                check(design["flight_limit"] == 4 and "flight" in design["source"]
                      and design["engine_args"][-2:] == ["--hicache-storage-backend-extra-config",
                                                        '{"prefetch_threshold":64}'], "Invalid flight design")
                wave["flight_limit"] = design["flight_limit"]
                wave["refill"] = "refill" in design
                if not wave["refill"]:
                    check(all(e["slot"] < 4 for e in client if e["event"] == "window_submit"),
                          "Unexpected same-plan continuation")
            reads, ranks = audit(client, engine, wave, sessions, stats["host_pool_tokens"] // effective.PAGE)
            if "flight_limit" in wave:
                epochs = [e for e in engine if e["event"] == "p3b_rank" and "global_plan" in e]
                wave.update(epochs_with_credit=sum(e["reclaimable"] > 0 for e in epochs),
                            peak_reclaimable=max((e["reclaimable"] for e in epochs), default=0),
                            small_reads=sum(0 < r["read_pages"] < 4 for r in reads),
                            min_read_pages=min((r["read_pages"] for r in reads if r["read_pages"]), default=0))
            stages.audit(client, engine, wave, sessions, attempt / "server.log")
            if wave["dispatch"] == "demand-v4" or "process_read_bytes" in status:
                io_metrics(wave, client, engine, status)
            if wave["dispatch"] in ("demand-v3", "demand-v4"):
                from p3b_scale.demand import verify_owner
                if "pipelined" in design:
                    check(design["registry_ack_limit"] == 4 and wave["refill"] and wave["retired_guard"],
                          "Missing guarded refill or registry limit")
                    wave.update(verify_owner.registry_acks(
                        client, design["registry_ack_limit"], native_fifo="owner_progress" in design and name in FIFO))
                if "owner_progress" in design:
                    from p3b_scale.demand.check_progress import audit_progress
                    wave.update(audit_progress(engine))
                if wave["dispatch"] == "demand-v4":
                    check_backend(design, wave, client, engine)
                    wave.update(verify_owner.verify_rows(
                        engine, {s["rid"] for s in sessions},
                        next(e["start_us"] for e in client if e["event"] == "tool_wait")))
                    if "io_observer" in design:
                        record_io = json.loads((attempt / "process_io.json").read_text())
                        process_metrics(wave, record_io, design["io_observer"], client)
                verify_owner.audit(wave, client, engine, stats["host_pool_tokens"] // effective.PAGE,
                                   batch=design["batch"])
            paired[key][name] = stats, outputs
            tables["summary"].append(wave)
            tables["events"].extend(sessions)
            for table, rows in (("reads", reads), ("ranks", ranks)):
                tables[table].extend(dict(run_id=wave["run_id"], design_key=key, policy=name, **r) for r in rows)
        except (ValueError, OSError, KeyError, TypeError, IndexError, AssertionError) as exc:
            record.update(status="rejected", error=f"{type(exc).__name__}: {exc}")
    for key, group in paired.items():
        if "Ours" not in group:
            continue
        for name, ref in group.items():
            if name == "Ours":
                continue
            try:
                pair = report.compare(group["Ours"], ref)
                mismatch = [k for k, value in pair.items() if k.startswith("same_") and not value]
                pair.update(eligible=not mismatch, error=",".join(mismatch))
            except ValueError as exc:
                pair = dict(design_key=key, policy="Ours", control=name, eligible=False, error=str(exc))
            tables["pairs"].append(pair)
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=HERE / "runs/demand")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    tables = collect(args.runs)
    check(tables["attempts"], "No demand attempts")
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (args.output / f"demand_{name}.csv").open("w", newline="", encoding="utf8") as stream:
            if rows:
                fields = list(dict.fromkeys(k for row in rows for k in row))
                writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        print(name, len(rows))
    check(tables["summary"], "No valid demand waves, see demand_attempts.csv")


if __name__ == "__main__":
    main()
