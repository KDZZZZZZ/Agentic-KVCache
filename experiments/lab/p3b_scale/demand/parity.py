"""Replay one P3b wave in P1 from its exact warm snapshot and original gaps.

Pool is the same total host capacity used by the active planner. Visible is
a sensitivity test that reserves the currently unrepresented host pages for
the whole wave. Neither counterfactual models the actual lifetime of duplicate
GPU/host copies. The calibrated hold estimate is also used as the CPU service
duration. No future GPU events enter the planner.

Compare read ordinals, including demand and prefetch on both sides. P1 starts
are simulated transfers; GPU start_us comes from the first actual transfer
batch, not the HTTP call or acknowledgement. Session numbers are zero-based
input positions. J is P1's sum of return-to-resume waits, not GPU TTFT.
"""
import argparse
from collections import defaultdict
import csv
import gzip
from itertools import zip_longest
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent))
import engine as lab  # noqa: E402
from gpu_replay import bucket, extent  # noqa: E402
import simulator  # noqa: E402

PAGE = 64


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def pages(spans):
    check(all(0 <= a <= b and a % PAGE == b % PAGE == 0 for a, b in spans), "Unaligned cache coverage")
    return {j for a, b in spans for j in range(a // PAGE, b // PAGE)}


def opening(design, group, events):
    def single(kind):
        e, = (e for e in events if e["event"] == kind)
        return e

    waits = [e for e in events if e["event"] == "tool_wait"]
    anchor, = {e["start_us"] for e in waits}
    warm = single("warm_state")["coverage"]
    pool = single("discovery")["pool"]
    free = single("owner_parity")["free"]
    capacity = pool["host_tokens"] // PAGE
    cfg = design["config"]
    check(len(waits) == len(warm) == design["n"] and pool["host_tokens"] % PAGE == 0, "Incomplete opening")
    overlap = gpu_only = host = 0
    jobs, sessions = [], []
    for i, (wait, row) in enumerate(zip(waits, group, strict=True)):
        sid = wait["sid"]
        gap = wait["due_us"] - anchor
        check(sid == row["sid"] and gap == row["turns"][1]["gap_us"], "Session or gap drift")
        total = len(row["turns"][0]["ids"]) // PAGE
        state = warm[sid]
        gpu, cpu = pages(state["gpu"]), pages(state["host"])
        host += len(cpu)
        overlap += len(gpu & cpu)
        gpu_only += len(gpu - cpu)
        skipped = extent(state["gpu"]) // PAGE
        remaining = total - skipped
        hot = extent(state["gpu"] + state["host"]) // PAGE - skipped
        check(0 <= hot <= remaining, "Invalid initial residency")
        if remaining:
            use = cfg["service_us_by_bucket"][bucket(total)]
            check(type(use) is int and use >= 0, "Uncalibrated duration")
            jobs.append((remaining, hot, gap, use))
            sessions.append(i)
    visible = sum(j[1] for j in jobs)
    check(host + free <= capacity and visible <= host, "Overfull host pool")
    stats = dict(host_configured=cfg["capacity"]["scaled"], host_pool=capacity, host_observed=host,
                 gpu_host_overlap=overlap, gpu_only=gpu_only, host_visible=visible, free_measured=free,
                 free_implied=capacity - visible, unrepresented=capacity - visible - free,
                 visible_capacity=visible + free, cpu_jobs=len(jobs), initial_missing=sum(a > b for a, b, *_ in jobs))
    return jobs, sessions, stats


def replay(jobs, sessions, policy, capacity, delta, batch):
    options = lab.execution(policy, matched=False, turn=0, batch=batch)
    check(options.pop("mode") == "paired-soft" and not options.pop("turn"), "Unsupported P1 execution")
    traces = [[simulator.Turn(n, due, u, u)] for n, _, due, u in jobs]
    result = simulator.simulate(traces, capacity, delta, profile="paired", mode="soft", actions=True,
                                initial=[r for _, r, _, _ in jobs], **options)
    check(result["recoveries"] == len(jobs) and result["peak_pages"] <= capacity, "Invalid replay")
    starts = [dict(session=sessions[e["i"]], start_us=e["at"], pages=e["pages"],
                   prefetch=e["at"] < jobs[e["i"]][2]) for e in result["events"] if e["event"] == "read_start"]
    check(sum(e["pages"] for e in starts) == result["read_pages"], "Missing read event")
    stats = {"cpu_" + k: result[k] for k in (
        "J_us", "replans", "return_replans", "read_pages", "evicted_pages", "overridden_pages",
        "capacity_refusals", "peak_pages", "zeros")}
    stats.update(refresh_on_return=options["refresh_on_return"], respect_order=options["respect_order"],
                 cpu_prefetch_reads=sum(e["prefetch"] for e in starts))
    cold = {i for i, (n, hot, _, _) in enumerate(jobs) if n > hot}
    early = {e["i"] for e in result["events"] if e["event"] == "read_start"
             and e["at"] < jobs[e["i"]][2]}
    ready = {e["i"] for e in result["events"] if e["event"] == "resume" and e["at"] == e["due"]}
    check(ready & cold <= early, "Cold resume without advance I/O")
    stats.update(cpu_cold_started_before_due=len(cold & early), cpu_cold_ready_by_due=len(cold & ready),
                 cpu_cold_ready_sessions=json.dumps(sorted(sessions[i] for i in cold & ready)))
    return starts, stats


def compare(cpu, hardware, events, delta, limit):
    waits = [e for e in events if e["event"] == "tool_wait"]
    index = {e["sid"]: i for i, e in enumerate(waits)}
    anchor, = {w["start_us"] for w in waits}
    physical = sorted([dict(session=int(r["session"]), start_us=round(float(r["start_us"]), 3),
                            pages=int(r["read_pages"]), prefetch=r["speculative"] == "True",
                            issue_us=round(float(r["issue_us"]), 3), end_us=round(float(r["end_us"]), 3))
                       for r in hardware if r["start_us"]], key=lambda r: r["start_us"])
    submits = [e for e in events if e["event"] == "action_submit" and e["kind"] == "prefetch"]
    replies = {e["message_id"]: e for e in events if e["event"] == "action_end" and e["kind"] == "prefetch"}
    cpu_hints = [e for e in cpu if e["prefetch"]]
    summary = dict(cpu_reads=len(cpu), gpu_reads=len(physical), gpu_prefetch_actions=len(submits),
                   first_target_diff=None, first_read_diff=None, first_time_diff=None)
    for k in range(2):
        tag = f"prefetch{k + 1}_"
        c = cpu_hints[k] if k < len(cpu_hints) else None
        g = submits[k] if k < len(submits) else None
        summary[tag + "cpu_session"] = c["session"] if c else None
        summary[tag + "cpu_us"] = c["start_us"] if c else None
        summary[tag + "gpu_session"] = index[g["sid"]] if g else None
        summary[tag + "gpu_submit_us"] = g["at_us"] - anchor if g else None
        summary[tag + "gpu_reply_us"] = replies[g["message_id"]]["at_us"] - anchor if g else None
        summary[tag + "submit_gap_us"] = g["at_us"] - anchor - c["start_us"] if c and g else None
    rows = []
    for j, (a, b) in enumerate(zip_longest(cpu, physical), start=1):
        same = bool(a and b and a["session"] == b["session"])
        same_read = bool(same and a["pages"] == b["pages"])
        lag = round(b["start_us"] - a["start_us"], 3) if a and b else None
        for key, differs in (("first_target_diff", not same), ("first_read_diff", not same_read),
                             ("first_time_diff", lag != 0)):
            if differs and summary[key] is None:
                summary[key] = j
        if j <= limit or j in (summary["first_target_diff"], summary["first_read_diff"], summary["first_time_diff"]):
            rows.append(dict(ordinal=j, same_target=same, same_target_pages=same_read, start_gap_us=lag,
                             cpu_session=a["session"] if a else None, cpu_pages=a["pages"] if a else None,
                             cpu_start_us=a["start_us"] if a else None, cpu_prefetch=a["prefetch"] if a else None,
                             cpu_end_us=a["start_us"] + a["pages"] * delta if a else None,
                             **{"gpu_" + k: b[k] if b else None for k in
                                ("session", "pages", "issue_us", "start_us", "end_us", "prefetch")}))
        if j <= 2:
            summary[f"read{j}_cpu_us"] = a["start_us"] if a else None
            summary[f"read{j}_gpu_us"] = b["start_us"] if b else None
            summary[f"read{j}_start_gap_us"] = lag
    return summary, rows


def compare_sessions(hardware, jobs, sessions, n):
    """Sum matching P1 sessions only. Readiness checks can lag the actual I/O."""
    by_index = {int(r["session"]): r for r in hardware}
    check(len(by_index) == len(hardware) == n and set(by_index) == set(range(n)), "Session mismatch")
    totals = dict(gpu_due_gate_us=0.0, gpu_due_admit_us=0.0, gpu_due_first_us=0.0, gpu_due_end_us=0.0,
                  gpu_gate_blocked_us=0.0, gpu_cohort_read_pages=0,
                  gpu_due_enqueue_us=0.0, gpu_enqueue_check_us=0.0, gpu_first_cycle_blocked_us=0.0,
                  gpu_first_cycle_ready_gaps_us=0.0,
                  gpu_warm_misses=0, gpu_new_misses=0, gpu_reads_outside_cpu=0, gpu_hot_read_pages=0)
    included = set(sessions)
    for job, i in zip(jobs, sessions, strict=True):
        row = by_index[i]
        due = int(row["due_us"])
        gate = float(row["gate_before_first_admit_us"])
        admit = float(row["first_admit_us"])
        check(job[2] == due and job[0] - job[1] == int(row["warm_missing_pages"])
              and due <= gate <= admit < float(row["first_us"]) + 1, "Inconsistent P1 cohort")
        totals["gpu_due_gate_us"] += gate - due
        entry, first_check = float(row["first_enqueue_us"]), float(row["first_check_us"])
        blocked, gaps = float(row["first_cycle_blocked_us"]), float(row["first_cycle_ready_gaps_us"])
        check(due <= entry <= first_check <= gate and min(blocked, gaps) >= 0
              and abs(first_check + blocked + gaps - gate) < .01, "Invalid readiness decomposition")
        totals["gpu_due_enqueue_us"] += entry - due
        totals["gpu_enqueue_check_us"] += first_check - entry
        totals["gpu_first_cycle_blocked_us"] += blocked
        totals["gpu_first_cycle_ready_gaps_us"] += gaps
        totals["gpu_gate_blocked_us"] += float(row["gate_blocked_us"])
        totals["gpu_cohort_read_pages"] += int(row["completed_pages"])
        totals["gpu_due_admit_us"] += admit - due
        totals["gpu_due_first_us"] += int(row["return_first_us"])
        totals["gpu_due_end_us"] += int(row["return_end_us"])
        if int(row["physical_ops"]):
            if job[0] == job[1]:
                totals["gpu_new_misses"] += 1
                totals["gpu_hot_read_pages"] += int(row["completed_pages"])
            else:
                totals["gpu_warm_misses"] += 1
    totals["gpu_reads_outside_cpu"] = sum(int(r["physical_ops"]) for i, r in by_index.items() if i not in included)
    return {k: round(v, 3) for k, v in totals.items()}


def collect(tables, runs, inputs, sizes, limit, capacities):
    def rows(name):
        with (tables / f"demand_{name}.csv").open(encoding="utf8", newline="") as f:
            yield from csv.DictReader(f)

    attempts = {a["run"]: a["attempt"] for a in rows("attempts") if a["status"] == "finished"}
    reads = defaultdict(list)
    for read in rows("reads"):
        reads[read["run_id"]].append(read)
    hardware = defaultdict(list)
    for session in rows("events"):
        hardware[session["run_id"]].append(session)
    for wave in rows("summary"):
        if sizes and int(wave["n"]) not in sizes:
            continue
        run = wave["run_id"]
        check(run in attempts and not wave["lane_error"], "Unaudited wave")
        folder = runs / run
        design = json.loads((folder / "design.json").read_text())
        row = design.pop("row")
        check(row["run_id"] == run and row["policy"] == wave["policy"]
              and lab.digest(design)[:12] == wave["design_key"], "Design drift")
        bundle = inputs / (design["pack"] + ".json.gz")
        check(lab.sha(bundle) == design["bundle_sha256"], "Bundle drift")
        group = json.loads(gzip.decompress(bundle.read_bytes()))
        with (folder / attempts[run] / "client.jsonl").open(encoding="utf8") as stream:
            events = [e for e in map(json.loads, stream) if e["event"] in {
                "tool_wait", "warm_state", "discovery", "owner_parity", "action_submit", "action_end"}]
        jobs, sessions, initial = opening(design, group, events)
        initial.update(compare_sessions(hardware[run], jobs, sessions, int(wave["n"])))
        check(initial["initial_missing"] == int(wave["warm_missing"]), "Opening mismatch")
        delta, batch = design["config"]["page_us"], design["batch"]
        for scope in capacities:
            cap = initial["host_pool" if scope == "pool" else "visible_capacity"]
            common = {k: wave[k] for k in ("run_id", "design_key", "dispatch", "n", "policy")}
            common.update(scope=scope, cpu_capacity=cap)
            starts, replayed = replay(jobs, sessions, row["policy"], cap, delta, batch)
            timing, details = compare(starts, reads[run], events, delta, limit)
            yield (dict(common, **initial, page_us=delta, batch=batch, **replayed, **timing),
                   [dict(common, **read) for read in details])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=HERE / "runs/demand")
    parser.add_argument("--inputs", type=Path, default=HERE / "inputs")
    parser.add_argument("--tables", type=Path, default=HERE)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--sizes", nargs="+", type=int)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--capacities", nargs="+", choices=("pool", "visible"), default=["pool", "visible"])
    args = parser.parse_args()
    summary, details = [], []
    for wave, reads in collect(args.tables, args.runs, args.inputs, args.sizes, args.limit, args.capacities):
        summary.append(wave)
        details.extend(reads)
    check(summary, "No matching audited waves")
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in (("parity", summary), ("first_reads", details)):
        with (args.output / f"demand_{name}.csv").open("w", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in data for k in row)),
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
        print(name, len(data))


if __name__ == "__main__":
    main()
