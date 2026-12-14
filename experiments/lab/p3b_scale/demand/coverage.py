"""Pre-return coverage of initially missing private prefixes in audited GPU waves.

Run after report_demand.py, pointing --tables to its output directory and
--runs to the matching raw logs. Counts are distinct sessions unless named
actions. Transfer completion is the end of a full speculative KV transfer,
not its publication time. A full host ready_scope is separate evidence,
observed at the client reply. Cache hits describe subsequent inference, not
the exact state at the tool deadline.

The Moore-Hodgson count maximizes punctual sessions only in a relaxed model:
all missing prefixes are available immediately on a single constant-rate
lane, initial hot pages persist, no capacity, command, queue or compute costs.
The calibrated page time is an estimate, not a physical speed limit.
"""
import argparse
from collections import defaultdict
import csv
import heapq
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
PAGE = 64


def ideal_count(jobs, start=0):
    """Jobs are (deadline, processing time) in microseconds from the barrier."""
    kept: list[int] = []
    elapsed = start
    for due, cost in sorted(jobs):
        if cost <= 0 or due < 0:
            raise ValueError("Invalid ideal job")
        heapq.heappush(kept, -cost)
        elapsed += cost
        if elapsed > due:
            elapsed += heapq.heappop(kept)
    return len(kept)


def full_host(reply, tokens):
    public = reply.get("public") or {}
    spans = sorted((s["coverage"]["start_token"], s["coverage"]["end_token"])
                   for s in public.get("ready_scope", []) if s["status"] == "completed"
                   and s["coverage"]["component"] == "full" and s["location"]["tier"] == "host")
    end = 0
    for a, b in spans:
        if a > end:
            break
        end = max(end, b)
    return end >= tokens


def summarize(wave, sessions, reads, client):
    waits = [e for e in client if e["event"] == "tool_wait"]
    anchor, = {w["start_us"] for w in waits}
    by_id = {waits[int(s["session"])]["sid"]: s for s in sessions}
    if (len(by_id) != len(sessions) or len(by_id) != len(waits) or len(waits) != int(wave["n"])
            or any(w["due_us"] - anchor != int(by_id[w["sid"]]["due_us"]) for w in waits)):
        raise ValueError("Session or deadline mismatch")
    cold = {sid: s for sid, s in by_id.items() if int(s["warm_missing_pages"]) > 0}
    if len(cold) != int(wave["warm_missing"]):
        raise ValueError("Initial missing count mismatch")
    page_us = int(wave["page_us"])
    jobs = [(int(s["due_us"]), int(s["warm_missing_pages"]) * page_us) for s in cold.values()]
    plan = next((e for e in client if e["event"] == "plan"), None)
    submit = [e for e in client if e["event"] == "action_submit" and e["kind"] == "prefetch"]
    ends = {e["message_id"]: e for e in client if e["event"] == "action_end" and e["kind"] == "prefetch"}
    if len(submit) != int(wave["prefetch_submitted"]) or len(ends) != len(submit):
        raise ValueError("Incomplete prefetch record")
    intents = [e for e in client if e["event"] == "read_intent"]
    first_submit = submit[0]["at_us"] - anchor if submit else None
    first_plan = plan["at_us"] - anchor if plan else None
    physical = defaultdict(list)
    for read in reads:
        if read["speculative"] == "True":
            physical[waits[int(read["session"])]["sid"]].append(read)

    submitted: set = set()
    timely_submit: set = set()
    timely_reply: set = set()
    timely_ready: set = set()
    timely_io: set = set()
    timely_issued: set = set()
    timely_started: set = set()
    first_reads: set = set()
    complete, timely_actions = 0, 0
    for intent, e in zip(intents, submit, strict=True):
        sid = e["sid"]
        reply = ends[e["message_id"]]
        if intent["sid"] != sid or reply["sid"] != sid or not reply["update"]["quiescent"]:
            raise ValueError("Unmatched prefetch or unsettled result")
        if sid not in cold:
            continue
        session = cold[sid]
        tokens = int(session["prefix_pages"]) * PAGE
        due = int(session["due_us"])
        start, end = e["at_us"] - anchor, reply["at_us"] - anchor
        submitted.add(sid)
        if plan and intent["plan_id"] == plan["plan_id"]:
            first_reads.add(sid)
        if start <= due:
            timely_submit.add(sid)
        if reply["update"]["status"] == "completed":
            complete += 1
            if end <= due:
                timely_actions += 1
                timely_reply.add(sid)
                if full_host(reply, tokens):
                    timely_ready.add(sid)
        # Only count a complete transfer of at least the original deficit in
        # one speculative operation targeting the entire prefix. Never sum
        # overlapping retries or attribute user-triggered reads to prefetch.
        until = min(end, due)
        for r in physical[sid]:
            if not start <= float(r["issue_us"]) <= until:
                continue
            timely_issued.add(sid)
            if r.get("start_us") and float(r["start_us"]) <= until:
                timely_started.add(sid)
            if (e["end_token"] == tokens and r["end_us"]
                    and float(r["issue_us"]) <= float(r["end_us"]) <= until
                    and int(r["issued_pages"]) == int(r["completed_pages"]) >= int(session["warm_missing_pages"])):
                timely_started.add(sid)
                timely_io.add(sid)
    if timely_reply != {sid for sid, s in cold.items() if s["prefetch_completed_by_due"] == "True"}:
        raise ValueError("Coverage disagrees with the audited request table")
    hits = {sid for sid, s in cold.items() if s["storage_tokens"] == "0"
            and int(s["cached_tokens"]) == PAGE * int(s["prefix_pages"])}
    result = {k: wave[k] for k in ("run_id", "design_key", "dispatch", "policy", "n")}
    result.update(page_us=page_us, initial_missing=len(cold), missing_pages=sum(p for _, p in jobs) // page_us,
                  first_plan_start_us=first_plan - plan["duration_us"] if plan else None,
                  first_plan_end_us=first_plan, first_submit_us=first_submit,
                  first_plan_missing=len(cold.keys() & set(plan["session_ids"])) if plan else 0,
                  first_plan_submitted=len(first_reads), submitted=len(submitted),
                  completed_actions=complete, timely_reply_actions=timely_actions,
                  no_tier_report=sum(not s["storage_tokens"] for s in cold.values()),
                  individually_feasible=sum(cost <= due for due, cost in jobs),
                  ideal_from_first_submit=ideal_count(jobs, first_submit) if submit else None)
    for key, count in (("timely_submit", len(timely_submit)), ("timely_reply", len(timely_reply)),
                       ("timely_full_transfer", len(timely_io)), ("timely_host_confirmed", len(timely_ready)),
                       ("resume_full_no_storage", len(hits)), ("timely_confirmed_and_hit", len(timely_ready & hits)),
                       ("ideal_from_barrier", ideal_count(jobs))):
        result[key] = count
        result[key + "_pct"] = 100 * count / len(cold) if cold else None
    # Partition by the furthest milestone observed by the tool deadline.
    # A full host reply may also be a hit that required no speculative I/O.
    remaining = set(cold)
    milestones = {}
    for label, reached in (("confirmed", timely_ready), ("transferred_unconfirmed", timely_io),
                           ("started_incomplete", timely_started), ("issued_not_started", timely_issued),
                           ("submitted_not_issued", timely_submit), ("no_submit", set(cold))):
        observed = remaining & reached
        result["due_" + label] = len(observed)
        milestones.update({int(cold[sid]["session"]): label for sid in observed})
        remaining -= reached
    result["cold_milestones"] = json.dumps(milestones, sort_keys=True, separators=(",", ":"))
    return result


def collect(tables, runs):
    def rows(name):
        with (tables / f"demand_{name}.csv").open(encoding="utf8", newline="") as stream:
            yield from csv.DictReader(stream)

    def groups(name):
        index = defaultdict(list)
        for row in rows(name):
            index[row["run_id"]].append(row)
        return index

    attempts = {a["run"]: a["attempt"] for a in rows("attempts") if a["status"] == "finished"}
    sessions, reads = groups("events"), groups("reads")
    for wave in rows("summary"):
        run = wave["run_id"]
        if run not in attempts or wave["lane_error"]:
            raise ValueError(f"Unaudited wave {run}")
        with (runs / run / attempts[run] / "client.jsonl").open(encoding="utf8") as stream:
            client = [e for e in map(json.loads, stream) if e["event"] in
                      {"tool_wait", "plan", "read_intent", "action_submit", "action_end"}]
        yield summarize(wave, sessions[run], reads[run], client)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=HERE / "runs/demand")
    parser.add_argument("--tables", type=Path, help="Directory written by report_demand.py (defaults to --output)")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    data = list(collect(args.tables or args.output, args.runs))
    if not data:
        raise ValueError("No audited waves")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "demand_coverage.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    print("coverage", len(data))


if __name__ == "__main__":
    main()
