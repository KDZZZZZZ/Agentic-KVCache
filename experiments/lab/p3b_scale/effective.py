"""Check wave decisions against control submissions, replies and measured recoveries.

Times are microseconds after wave start. "90" means at or before the nearest-rank
90th percentile of tool due times, not the 90th percentile of client arrivals.
A completed action is a control reply, not a timestamp of physical availability.
Extra pages are relative to the decision snapshot, not attributed file reads.
"""
import argparse
from collections import defaultdict, deque
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from p3b_scale import report  # noqa: E402
from p3b_scale.residency import QUEUE  # noqa: E402

PAGE = 64
CONTROLS = {"A", "TripleKV-Oracle", "Ours", "MDD-Base"}
check = report.verify


def target(plan, sid, total, op, batch):
    """Convert scheduler-relative pages to the absolute private-prefix endpoint."""
    j = plan["session_ids"].index(sid)
    n, hot, _, _ = plan["jobs"][j]
    gpu = total - n
    check(0 <= gpu and 0 <= hot <= n, "Impossible prefix projection")
    rule = plan.get("projection")
    if op == "acquire":
        keep = rule["priority"][j] if rule else plan["keep"][j]
        return gpu + keep if keep else 0, 0
    count = min(n - hot, batch or n)
    if rule:
        chosen = rule["target"]
        check(chosen and chosen[0] == j, "Read differs from TripleKV FIFO projection")
        count = chosen[1]
    check(0 < count <= n - hot, "Invalid missing read")
    return gpu + hot + count, count


def action_rows(events, requests, anchor, batch):
    plans: dict = {}
    intents: dict = defaultdict(deque)
    claims: dict = {}
    submits: dict = {}
    ends: dict = {}
    for e in events:
        what = e["event"]
        if what == "plan":
            key = e.get("plan_id", len(plans) + 1)
            check(key not in plans, "Duplicate plan")
            plans[key] = e
        elif what in ("read_intent", "pin_intent"):
            check(e["plan_id"] in plans, "Unknown intent plan")
            op = "prefetch" if what == "read_intent" else e.get("mode", "acquire")
            intents[op, e["sid"], e["end_token"]].append(e)
        elif what == "action_submit":
            sid, mid, end = e["sid"], e["message_id"], e["end_token"]
            details = e["details"]
            check(mid not in submits and sid in requests and end > 0 and end % PAGE == 0, "Invalid submit")
            op = details["mode"] if e["kind"] == "pin" else e["kind"]
            check(op in ("acquire", "release", "prefetch"), "Unsupported operation")
            intent = intents[op, sid, end].popleft() if intents[op, sid, end] else None
            if op == "release":
                prior = claims.get(details["claim_id"])
                if not prior or prior[:2] != (sid, end):
                    raise ValueError("Release differs from acquisition")
                pid = prior[2]
            else:
                check(plans, "No plan for submit")
                latest = next(reversed(plans))
                if "plan_id" in plans[latest]:
                    check(intent is not None, "Missing matching intent")
                pid = intent["plan_id"] if intent else latest
                if op == "acquire":
                    cid = details["claim_id"]
                    check(not intent or intent.get("claim_id", cid) == cid, "Mismatched claim")
                    if cid in claims:
                        # Reconciliation can retry the same plan after another
                        # session returns. A terminal miss acquired no protection.
                        prior = claims[cid]
                        reply = ends.get(prior[3], {})
                        update = reply.get("update", {})
                        check(prior[:3] == (sid, end, pid) and submits[prior[3]][0]["details"] == details
                              and update.get("quiescent") is True and update.get("status") == "missing"
                              and update.get("completed_steps") == [] and reply["at_us"] <= e["at_us"],
                              "Duplicate claim without a confirmed miss")
                    claims[cid] = sid, end, pid, mid
            plan = plans[pid]
            check(plan["at_us"] <= e["at_us"] and sid in plan["session_ids"], "Plan/action mismatch")
            expected, count = target(plan, sid, requests[sid]["actual_lcp_pages"],
                                     op if op != "release" else "acquire", batch)
            check(end == PAGE * expected, f"Plan/submit prefix mismatch {op} {mid}")
            if intent and op == "prefetch":
                check(intent.get("count", count) == count and intent.get("start_page", expected - count) == expected - count,
                      "Read intent disagrees with planned range")
            submits[mid] = (e, pid, op, count)
        elif what == "action_end":
            mid = e["message_id"]
            check(mid in submits and mid not in ends, "Duplicate or unmatched action end")
            submit = submits[mid][0]
            check(e["sid"] == submit["sid"] and e["kind"] == submit["kind"]
                  and submit["at_us"] <= e["at_us"], "Mismatched reply")
            ends[mid] = e
    check(not any(intents.values()), "Intent without submission")
    for mid, (e, pid, op, count) in submits.items():
        r = requests[e["sid"]]
        reply = ends.get(mid, {})
        update = reply.get("update", {})
        terminal = reply.get("at_us")
        success = update.get("status") == "completed"
        scope = (reply.get("public") or {}).get("ready_scope", [])
        ready = report.extent([(x["coverage"]["start_token"], x["coverage"]["end_token"]) for x in scope])
        j = plans[pid]["session_ids"].index(e["sid"])
        n, hot, _, _ = plans[pid]["jobs"][j]
        if success and scope and op == "prefetch":
            check(ready >= e["end_token"], "Completed reply lacks requested coverage")
        yield dict(sid=e["sid"], plan_id=pid, first_plan=pid == next(iter(plans)), op=op,
                   plan_missing_pages=n - hot, plan_rank=plans[pid]["order"].index(j) + 1,
                   plan_keep=plans[pid]["keep"][j], action_id=e.get("action_id"),
                   plan_us=plans[pid]["at_us"] - anchor, submit_us=e["at_us"] - anchor,
                   reply_us=terminal - anchor if reply else None, status=update.get("status", "unanswered"),
                   steps="|".join(update.get("completed_steps", [])), due_us=r["due_us"] - anchor,
                   submitted_prefix_pages=e["end_token"] // PAGE, submitted_extra_pages=count,
                   ready_prefix_pages=ready // PAGE if scope and op == "prefetch" else None,
                   submitted_by_due=e["at_us"] <= r["due_us"], completed_by_due=success and terminal <= r["due_us"],
                   completed_by_sent=success and terminal <= r["sent_us"])


def state(plan):
    # Repeated polls of unchanged coverage must not count as new scheduling opportunities.
    return (plan["free"], tuple(sorted((sid, n, hot) for sid, (n, hot, _, _) in
                                      zip(plan["session_ids"], plan["jobs"], strict=True))))


def audit(events, queue_us, batch):
    waits = [e for e in events if e["event"] == "tool_wait"]
    requests = {e["sid"]: e for e in events if e["event"] == "request"}
    check(waits and {w["sid"] for w in waits} == requests.keys() and len(waits) == len(requests)
          and all(w["due_us"] == requests[w["sid"]]["due_us"] for w in waits),
          "Incomplete requests or changed deadlines")
    anchor, = {w["start_us"] for w in waits}
    cutoff = sorted(w["due_us"] for w in waits)[(9 * len(waits) + 9) // 10 - 1]
    p90 = cutoff - anchor
    plans = [e for e in events if e["event"] == "plan" and e["at_us"] <= cutoff]
    competing = [p for p in plans if sum(n > hot for n, hot, _, _ in p["jobs"]) >= 2]
    snapshots = [e["at_us"] - anchor for e in events if e["event"] == "snapshot"]
    actions = list(action_rows(events, requests, anchor, batch))
    reads = [a for a in actions if a["op"] == "prefetch"]
    early = [a for a in reads if a["submit_us"] <= p90]
    completed = [a for a in early if a["status"] == "completed" and a["reply_us"] <= p90]
    pins = [a for a in actions if a["op"] == "acquire"]
    releases = [a for a in actions if a["op"] == "release"]
    sessions = []
    initial: dict = next((e["coverage"] for e in events if e["event"] == "warm_state"), {})
    index = {w["sid"]: i for i, w in enumerate(waits)}
    for sid, i in index.items():
        r = requests[sid]
        meta = r["meta"]
        tier = meta.get("cached_tokens_details") or {}
        own = [a for a in reads if a["sid"] == sid]
        missing = None
        if sid in initial:
            state0 = initial[sid]
            hot = report.extent(state0["gpu"] + state0["host"]) // PAGE
            missing = max(0, r["actual_lcp_pages"] - hot)
        if tier:
            check(sum(tier[k] for k in ("device", "host", "storage")) == meta["cached_tokens"],
                  "Inconsistent tier hits")
        sessions.append(dict(session=i, due_us=r["due_us"] - anchor, sent_us=r["sent_us"] - anchor,
                             return_first_us=r["first_us"] - r["due_us"], return_end_us=r["last_us"] - r["due_us"],
                             queue_us=queue_us.get(r["rid"]), prefix_pages=r["actual_lcp_pages"], warm_missing_pages=missing,
                             cached_tokens=meta["cached_tokens"], device_tokens=tier.get("device"),
                             host_tokens=tier.get("host"), storage_tokens=tier.get("storage"),
                             read_submits=len(own), read_extra_pages=sum(a["submitted_extra_pages"] for a in own),
                             read_completed=sum(a["status"] == "completed" for a in own),
                             prefetch_completed_by_due=any(a["completed_by_due"] for a in own),
                             pin_missing=sum(a["sid"] == sid and a["status"] == "missing" for a in pins)))
    for action in actions:
        action["session"] = index[action.pop("sid")]
    timely = {a["session"] for a in completed if a["completed_by_due"]}
    summary = dict(
        p90_due_us=p90, first_snapshot_us=snapshots[0] if snapshots else None,
        second_snapshot_us=snapshots[1] if len(snapshots) > 1 else None,
        snapshots90=sum(t <= p90 for t in snapshots), plans90=len(plans), multi_plans90=len(competing),
        distinct_multi90=len({state(p) for p in competing}), read_plans90=len({a["plan_id"] for a in early}),
        prefetch_submitted90=len(early), prefetch_sessions90=len({a["session"] for a in early}),
        prefetch_completed90=len(completed), completed_sessions90=len({a["session"] for a in completed}),
        sessions_on_time90=len(timely),
        on_time_full_no_storage90=sum(sessions[i]["storage_tokens"] == 0 and
                                     sessions[i]["cached_tokens"] == PAGE * sessions[i]["prefix_pages"] for i in timely),
        prefetch_submitted=len(reads), first_plan_reads=sum(a["first_plan"] for a in reads),
        submitted_extra_pages=sum(a["submitted_extra_pages"] for a in reads),
        prefetch_completed=sum(a["status"] == "completed" for a in reads),
        prefetch_completed_by_due=sum(a["completed_by_due"] for a in reads),
        prefetch_completed_by_sent=sum(a["completed_by_sent"] for a in reads),
        pin_submitted=len(pins), pin_completed=sum(a["status"] == "completed" for a in pins),
        pin_completed_by_due=sum(a["completed_by_due"] for a in pins),
        pin_missing=sum(a["status"] == "missing" for a in pins),
        pin_failed=sum(a["status"] not in ("completed", "unanswered") for a in pins),
        release_submitted=len(releases), release_completed=sum(a["status"] == "completed" for a in releases),
        release_expired=sum("protection_expired" in a["steps"] for a in releases),
        unanswered=sum(a["status"] == "unanswered" for a in actions),
        sum_queue_us=sum(x["queue_us"] for x in sessions) if all(x["queue_us"] is not None for x in sessions) else None,
        sum_return_first_us=sum(x["return_first_us"] for x in sessions),
        sum_return_end_us=sum(x["return_end_us"] for x in sessions),
    )
    return summary, sessions, actions


def check_lane(events, design=None):
    """Reject uncertain transfers and orphaned claims even if all users resumed."""
    design = design or {}
    allow_windows = design.get("dispatch") in ("demand-v3", "demand-v4")
    sliding = (design.get("dispatch") == "demand-v4" and design.get("flight_limit") == 4
               and design.get("row", {}).get("policy") in ("Ours", "MDD-Base"))
    windows: set[str] = set()
    window = None
    size = 0
    members: set[str] = set()
    active: set[str] = set()
    pending = {}
    held = set()
    for event in events:
        what = event["event"]
        check(what not in ("control_timeout", "read_lane_closed"), "Read outcome is uncertain")
        if what == "window_submit":
            window_id, size = event.get("batch_message_id"), event.get("size")
            check(allow_windows and window is None and (not active or sliding), "Unexpected or overlapping window")
            if sliding:
                check(size == 1 and len(active) < 4, "Exceeded sliding prefetch limit")
            check(isinstance(window_id, str) and window_id and window_id not in windows
                  and type(size) is int and 1 <= size <= 4 and event.get("limit", 4) == 4,
                  "Invalid prefetch window")
            window = window_id
            windows.add(window_id)
            members.clear()
        elif what == "action_submit":
            key = event["message_id"]
            check(key not in pending, "Duplicate pending action")
            pending[key] = event
            if event["kind"] == "prefetch":
                batch = event.get("batch_message_id")
                if window is None:
                    check(not sliding and not active and batch is None, "Overlapping or undeclared reads")
                else:
                    index = str(len(members))
                    check(batch == window and len(members) < size and event["sid"] not in members
                          and event.get("action_id") == index and key == f"{window}.{index}",
                          "Invalid prefetch window member")
                    members.add(event["sid"])
                    if sliding:
                        check(all(pending[k]["sid"] != event["sid"] for k in active),
                              "Overlapping reads for one session")
                        # A complete single-member declaration releases only the
                        # submission slot. Its read stays active until quiescence.
                        window = None
                active.add(key)
        elif what == "action_end":
            key = event["message_id"]
            check(key in pending and event["update"].get("quiescent")
                  and event["update"]["status"] not in {"received", "queued", "accepted", "running", "cancelling"},
                  "No terminal action")
            request = pending.pop(key)
            if request["kind"] == "prefetch":
                check(key in active and all(event.get(k) == request.get(k)
                                            for k in ("batch_message_id", "action_id", "sid", "kind")),
                      "Unexpected read end")
                check(window is None or len(members) == size, "Incomplete window submission")
                active.remove(key)
                if not active:
                    window = None
            elif event["update"]["status"] == "completed":
                details = request["details"]
                claim = details["claim_id"]
                if details["mode"] == "acquire":
                    check(claim not in held, "Duplicate acquire")
                    held.add(claim)
                else:
                    check(claim in held, "Unmatched release")
                    held.remove(claim)
    check(not pending and not held and not active and window is None, "Unanswered action or unclosed protection")


def verify_reuse(events, design, capacity):
    """Recompute skipped decisions and verify the native actions are unchanged."""
    prev = None
    count = 0
    row = design["row"]
    decide = None
    for event in events:
        if event["event"] == "plan":
            prev = event
        if event["event"] != "hot_reuse":
            continue
        if prev is None:
            raise ValueError("Missing prior hot plan")
        jobs = event["jobs"]
        check(prev["plan_id"] == event["plan_id"] and prev["session_ids"] == event["session_ids"]
              and prev["free"] == event["free"] and len(jobs) == len(prev["jobs"]), "Missing hot plan")
        check(all(n == r == old[0] == old[1] and 0 < due <= old[2] and estimate == old[3]
                  for (n, r, due, estimate), old in zip(jobs, prev["jobs"])), "Hot projection drift")
        decide = decide or report.replay_planner(row)
        check(decide, "Missing hot planner")
        p = decide(tuple(map(tuple, jobs)), prev.get("planning_cap", capacity), design["config"]["page_us"])
        check(list(p.order) == prev["order"] and list(p.keep) == prev["keep"], "Hot decision drift")
        # TripleKV keeps updating its clock-dependent gates and FIFO projection.
        # Its static layout delay is unused for requests that have no missing pages.
        projection = prev["projection"]
        if projection:
            check(projection["priority"] == event["priority"] and projection["target"] is None, "Pin drift")
        else:
            check(list(p.delay) == prev["delay"], "Hot delay drift")
        count += 1
    return count


def inspect(path, series, paired=None):
    stats, outputs = report.inspect(path)
    design = json.loads((path.parents[1] / "design.json").read_text())
    queues = {}
    with path.with_name("server.log").open(encoding="utf8", errors="replace") as f:
        for line in f:
            hit = QUEUE.search(line)
            if hit:
                check(hit[1] not in queues, "Ambiguous queue measurement")
                queues[hit[1]] = round(float(hit[2]) * 1000)
    events = list(report.rows(path.with_name("client.jsonl")))
    metrics, sessions, actions = audit(events, queues, design["batch"])
    metrics["lane_error"] = ""
    if series == "active":
        parity, = (e for e in events if e["event"] == "owner_parity")
        check(parity["sessions"] == len(sessions), "Missing preflight owner parity")
        check(stats["p1_status"] in {"native", "verified"}, "Unverified planner")
        try:
            check_lane(events, design)
        except ValueError as err:
            metrics["lane_error"] = str(err)
        if paired is not None and not metrics["lane_error"]:
            group = paired[stats["design_key"]]
            check(stats["policy"] not in group, "Duplicate active strategy")
            group[stats["policy"]] = stats, outputs
    owner = [e for e in events if e["event"] == "owner_snapshot"]
    metrics.update(controller_sha256=design["versions"].get("active.py"),
                   hot_reuse_checked=verify_reuse(events, design, stats["host_pool_tokens"] // PAGE),
                   owner_queries=len(owner), unavailable=sum(e["unavailable"] for e in owner),
                   owner_total_us=sum(e["owner_us"] for e in owner),
                   query_total_us=sum(e["elapsed_us"] for e in owner),
                   plan_total_us=sum(e["duration_us"] for e in events if e["event"] == "plan"),
                   control_exceptions=sum(e["event"] == "control_error" for e in events),
                   submit_lag_us=stats["sum_submit_lag_us"],
                   warm_sha256=stats["warm_sha256"], first_prefetch_us=stats["first_prefetch_us"])
    for k in ("sum_return_first_us", "sum_return_end_us", "first_snapshot_us", "second_snapshot_us"):
        check(stats[k] == metrics[k], f"Report drift: {k}")
    common = dict(series=series, run_id=stats["run_id"], design_key=stats["design_key"],
                  dispatch=stats["dispatch"], repeat=design.get("repeat"), n=stats["concurrency"],
                  policy=stats["policy"])
    cfg = design["config"]
    keep = ("p1_status", "p1_checked", "warm_missing", "timed_gets", "requests_with_queue_time",
            "resumes_with_tier_report", "resumes_with_storage_hit", "resumed_device_hit_tokens",
            "resumed_host_hit_tokens", "resumed_storage_hit_tokens", "control_errors")
    wave = dict(common, **metrics, **{k: stats[k] for k in keep}, page_us=cfg["page_us"],
                service_us_by_bucket=json.dumps(cfg["service_us_by_bucket"]),
                calibration=design.get("calibration", "legacy"))
    return wave, [dict(common, **s) for s in sessions], [dict(common, **a) for a in actions]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=HERE / "runs")
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--all", action="store_true", help="Include historical candidate waves")
    args = parser.parse_args()
    tables: dict[str, list] = {"effective": [], "effective_sessions": [], "effective_actions": [],
                              "active_pairs": [], "active_attempts": []}
    paired: dict[str, dict] = defaultdict(dict)
    for series, root in (("original", args.runs), ("reverse", args.runs / "reverse/runs"),
                         ("active", args.runs / "active")):
        seen = set()
        for path in sorted(root.glob("*/attempt-*/status.json")):
            status = json.loads(path.read_text())
            if series == "active":
                tables["active_attempts"].append(dict(run=path.parents[1].name, attempt=path.parent.name,
                                                     status=status["status"], error=report.attempt_error(path, status)))
            if status["status"] != "finished":
                continue
            design = json.loads((path.parents[1] / "design.json").read_text())
            if design.get("initial") != "ready":
                continue
            if not args.all and series != "active" and status["row"]["policy"] not in CONTROLS:
                continue
            run = status["row"]["run_id"]
            check(run not in seen, f"Duplicate completed attempt: {run}")
            seen.add(run)
            wave, sessions, actions = inspect(path, series, paired)
            if series == "active" and wave["lane_error"]:
                tables["active_attempts"][-1].update(status="rejected", error=wave["lane_error"])
            tables["effective"].append(wave)
            tables["effective_sessions"].extend(sessions)
            tables["effective_actions"].extend(actions)
    check(tables["effective"], "No ready waves")
    for group in paired.values():
        comparisons, _ = report.comparisons(group)
        tables["active_pairs"].extend(comparisons)
    args.output.mkdir(exist_ok=True, parents=True)
    for name, rows in tables.items():
        with (args.output / f"{name}.csv").open("w", newline="", encoding="utf8") as f:
            if rows:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        print(name, len(rows))


if __name__ == "__main__":
    main()
