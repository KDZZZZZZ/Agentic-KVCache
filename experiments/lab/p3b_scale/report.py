"""Reconstruct and pair completed GPU waves without starting an engine."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
from collections import defaultdict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import methods  # noqa: E402
import engine as lab  # noqa: E402
from gpu_replay import extent  # noqa: E402

sys.path.insert(0, str(HERE.parents[1]))
from check_algorithm_index import plugins  # noqa: E402

sys.path.insert(0, str(HERE.parents[1] / "redesign/gpu"))
from summarize import describe, rows  # noqa: E402
sys.path.pop(0)  # Keep the CPU lab's run.py ahead of the unrelated GPU run.py.


def verify(ok, message):
    if not ok:
        raise ValueError(message)


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def replay_planner(row):
    """Resolve only lab implementations, never arbitrary paths from run metadata."""
    name, recorded = row["policy"], row["planner_sha256"]
    extension = None
    if name not in methods.NAMES:
        extension = plugins().get(name)
        if not extension or recorded.get(lab.relative(extension)) != lab.sha(extension):
            return None
    try:
        current = lab.sources(name, extension)
        if name == "TripleKV-Oracle":
            current["triple.py"] = lab.sha(HERE / "triple.py")
        if name == "CacheWise" and "demand_order" in row:
            for path in (HERE / "demand/extend.py", HERE / "demand/cachewise.py", methods.ARCHIVE / "gpu_paper.py"):
                current[lab.relative(path)] = lab.sha(path)
    except (FileNotFoundError, ModuleNotFoundError):
        return None  # A dependency of a historical planner may no longer exist.
    if recorded != current:
        return None
    if extension:
        return lab.plugin(extension, recorded[lab.relative(extension)]).decide
    return lambda jobs, capacity, delta: methods.decide(name, list(jobs), capacity, delta)


def check_plans(row, plans, capacity, delta, *, visible=False):
    if row["policy"] == "A":
        return "native", 0
    decide = replay_planner(row)
    if not decide:
        return "unverified", 0
    for plan in plans:
        cap = capacity
        if visible:
            cap = max(max(j[0] for j in plan["jobs"]), sum(j[1] for j in plan["jobs"]) + plan["free"])
            verify(0 <= plan["free"] and cap == plan["planning_cap"] <= capacity, "Planning capacity drift")
        p1 = decide(tuple(map(tuple, plan["jobs"])), cap, delta)
        verify(all(list(getattr(p1, key)) == plan[key] for key in ("order", "keep", "delay")),
               f"P1 decision diverged from the logged plan for {row['policy']}")
    return ("verified" if plans else "no-plans"), len(plans)


def inspect(path):
    run = path.parents[1]
    design = json.loads((run / "design.json").read_text())
    row = design.pop("row")
    key = fingerprint(design)[:12]
    policy_key = fingerprint(row["planner_sha256"])[:12]
    verify(f"_{key}_{policy_key}_" in run.name and row["run_id"] == run.name, run)
    content = (HERE / "inputs" / (row["pack"] + ".json.gz")).read_bytes()
    verify(hashlib.sha256(content).hexdigest() == design["bundle_sha256"], "Input drift")
    group = json.loads(gzip.decompress(content))
    n = design["n"]
    status = json.loads(path.read_text())
    verify(status["row"] == row and len(group) == n == row["restores"], "Design mismatch")
    stats = describe(path)
    events = defaultdict(list)
    for event in rows(path.parent / "client.jsonl"):
        events[event["event"]].append(event)
    waits = {e["sid"]: e for e in events["tool_wait"]}
    requests = {e["sid"]: e for e in events["request"]}
    anchor, = {e["start_us"] for e in events["tool_wait"]}
    verify(len(waits) == len(events["tool_wait"]) == len(requests) == n == stats["restores_measured"]
           and not stats["request_errors"] and not events["request_failure"], "Incomplete wave")
    source = (HERE.parent / "datasets/holdout/copilot.json.gz").read_bytes()
    verify(hashlib.sha256(source).hexdigest() == design["input_sha256"], "Source drift")
    sets = json.loads(gzip.decompress(source))["sets"]
    verify(not {s["session_id"] for s in sets["cal"]}.intersection(requests), "Calibration session reused")
    source_pack = row["pack"].split("-")[1]
    for entry, sess in zip(sets[source_pack], group):
        verify(entry["session_id"] == sess["sid"] and
               entry["records"][0]["gap_us"] == sess["turns"][1]["gap_us"] and
               entry["records"][0]["n_pages"] == sess["source_pages"], "Source mismatch")
    verify(len({r["rid"] for r in requests.values()}) == n, "Duplicate request")
    for s in group:
        sid = s["sid"]
        turn = s["turns"][1]
        r = requests[sid]
        verify(waits[sid]["due_us"] == r["due_us"] == anchor + turn["gap_us"] and
               r["due_us"] <= r["sent_us"] <= r["first_us"] <= r["last_us"], f"Timing {sid}")
        pages = len(s["turns"][0]["ids"]) // 64
        verify(r["actual_lcp_pages"] == pages and r["output_tokens"] == turn["output"]
               and r["input_tokens"] == len(turn["ids"]), f"Truncated {sid}")
    plans = events["plan"]
    observations = events["snapshot"]
    warm, = events["warm_state"]
    verify(set(warm["coverage"]) == set(waits), "Incomplete warm projection")
    warm_jobs = warm_missing = 0
    for s in group:
        state = warm["coverage"][s["sid"]]
        total = len(s["turns"][0]["ids"]) // 64
        warm_jobs += extent(state["gpu"]) // 64 < total
        warm_missing += extent(state["gpu"] + state["host"]) // 64 < total
    first = observations[0] if observations else {}
    first_us = first["at_us"] - anchor if first else None
    second = observations[1] if len(observations) > 1 else None
    prefetch = next((a for a in events["action_submit"] if a["kind"] == "prefetch"), None)
    if row["policy"] == "A":
        verify(not plans and not events["action_submit"], "Unexpected native override")
    for plan in plans:
        verify(plan["policy"] == row["policy"] and sorted(plan["order"]) == list(range(len(plan["jobs"]))) and
               len(plan["keep"]) == len(plan["jobs"]) == len(plan["session_ids"]) == len(plan["delay"]) and
               all(type(d) is int and d >= 0 for d in plan["delay"]) and
               all(0 <= k <= job[1] <= job[0] for k, job in zip(plan["keep"], plan["jobs"])),
               "Invalid plan")
        if row["policy"] == "TripleKV-Oracle":
            projection = plan["projection"]
            verify(len(projection["priority"]) == len(plan["jobs"]), "Missing TripleKV state")
            if projection["target"] is not None:
                index, extra = projection["target"]
                n_pages, hot, _, _ = plan["jobs"][index]
                verify(0 < extra <= n_pages - hot, "Invalid FIFO target")
    missing = [sum(j[0] > j[1] for j in e["jobs"]) for e in plans]
    pending = sorted([(r["sent_us"], 1) for r in requests.values()] +
                     [(r["last_us"], -1) for r in requests.values()])
    in_flight = peak = 0
    for _, change in pending:
        in_flight += change
        peak = max(peak, in_flight)
    prep, = events["cache_preparation"]
    initial = design.get("initial", "poll")
    if initial == "ready":
        discovery, = events["discovery"]
        verify(prep["mode"] == "as_written" and prep["files"] == design["pages"]
               and prep["logical_bytes"] == design["pages"] * discovery["pool"]["page_bytes"]
               and prep["at_us"] <= warm["at_us"] <= anchor and not events["warm_timeout"],
               "Timed before mandatory L3 preparation completed")
    checked, count = check_plans(row, plans, stats["host_pool_tokens"] // 64, design["config"]["page_us"],
                                 visible=design.get("dispatch") in ("demand-v3", "demand-v4"))
    stats.update(design_key=key, initial=initial, dispatch=design.get("dispatch", "serial"),
                 n_pages=design["pages"], storage_files=prep["files"], p1_status=checked, p1_checked=count,
                 peak_client_inflight=peak,
                 warm_jobs=warm_jobs, warm_missing=warm_missing,
                 first_snapshot_us=first_us, first_pending=first.get("pending"),
                 first_missing=first.get("missing"), first_jobs=first.get("jobs"),
                 second_snapshot_us=second["at_us"] - anchor if second else None,
                 second_missing=second["missing"] if second else None,
                 first_decision_us=plans[0]["duration_us"] if plans else None,
                 first_prefetch_us=prefetch["at_us"] - anchor if prefetch else None,
                 pins_before_prefetch=sum(a["kind"] == "pin" and a["at_us"] < prefetch["at_us"]
                                          for a in events["action_submit"]) if prefetch else None,
                 due_by_first_prefetch=sum(r["due_us"] <= prefetch["at_us"] for r in requests.values())
                 if prefetch else None,
                 due_by_snapshot=sum(r["due_us"] <= first["at_us"] for r in requests.values()) if first else None,
                 snapshots=len(observations), observed_multi=sum(e["missing"] >= 2 for e in observations),
                 observed_peak_missing=max((e["missing"] for e in observations), default=None),
                 pin_unavailable=len(events["pin_unavailable"]), stale=len(events["stale_or_shared_snapshot"]),
                 fifo_proposals=sum(bool(e["projection"] and e["projection"]["target"]) for e in plans),
                 priority_plans=sum(bool(e["projection"] and any(e["projection"]["priority"])) for e in plans),
                 peak_jobs=max((len(e["jobs"]) for e in plans), default=None),
                 peak_missing=max(missing, default=None), multi_missing=sum(x >= 2 for x in missing),
                 partial_keep=sum(any(0 < k < j[1] for j, k in zip(p["jobs"], p["keep"])) for p in plans),
                 sum_return_first_us=sum(r["first_us"] - r["due_us"] for r in requests.values()),
                 sum_return_end_us=sum(r["last_us"] - r["due_us"] for r in requests.values()),
                 sum_submit_lag_us=sum(r["sent_us"] - r["due_us"] for r in requests.values()),
                 sum_jct_us=sum(r["last_us"] - anchor for r in requests.values()),
                 wave_us=max(r["last_us"] for r in requests.values()) - anchor)
    return stats, {s: r["output_sha"] for s, r in requests.items()}


def output(name, data):
    with (HERE / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def compare(subject, control):
    trial, outputs = subject
    ref, expected = control
    verify(trial["design_key"] == ref["design_key"] and trial["dispatch"] == ref["dispatch"]
           and trial["initial"] == ref["initial"], "Design mismatch")
    verify(outputs.keys() == expected.keys(), "Session mismatch")
    pair = dict(design_key=trial["design_key"], initial=trial["initial"], dispatch=trial["dispatch"],
                pack=trial["pack"], n=trial["concurrency"], policy=trial["policy"], control=ref["policy"],
                same_warm=trial["warm_sha256"] == ref["warm_sha256"],
                same_lengths=trial["token_lengths_sha256"] == ref["token_lengths_sha256"],
                same_lcp=trial["prior_lcp_sha256"] == ref["prior_lcp_sha256"],
                same_pools=all(trial[k] == ref[k] for k in ("gpu_pool_tokens", "host_pool_tokens")),
                same_file_count=trial["storage_files"] == ref["storage_files"],
                outputs_differ=sum(outputs[k] != expected[k] for k in outputs))
    timings = ("sum_return_first_us", "sum_return_end_us", "sum_jct_us", "wave_us", "timed_gets")
    for metric in timings:
        pair[metric + "_gain_pct"] = 100 * (1 - trial[metric] / ref[metric]) if ref[metric] else None
    for metric in (*timings, "run_id", "p1_status", "p1_checked", "first_prefetch_us", "pins_before_prefetch",
                   "due_by_first_prefetch", "completed_pins", "completed_prefetches", "completed_demotes",
                   "control_errors", "noncompleted_actions", "unavailable_residency_responses"):
        pair[metric] = trial[metric]
        pair["ref_" + metric] = ref[metric]
    return pair


def comparisons(group):
    ours, candidates = [], []
    for name, trial in group.items():
        if name != "Ours" and "Ours" in group:
            ours.append(compare(group["Ours"], trial))
        if name not in ("A", "TripleKV-Oracle", "MDD-Base", "Ours"):
            for ref in ("Ours", "MDD-Base"):
                if ref in group:
                    candidates.append(compare(trial, group[ref]))
    return ours, candidates


def attempt_error(path, status):
    if status.get("error") or status["status"] == "finished":
        return status.get("error", "")
    # asyncio.TimeoutError may have an empty string representation.
    for event in rows(path.with_name("client.jsonl")):
        if event["event"] == "warm_timeout":
            last = event.get("last") or {}
            return (f"warm_timeout after {event['timeout_s']} s: "
                    f"{last.get('files')}/{event['expected_files']} files, no measured wave")
    return ""


def main():
    completed: dict[str, dict] = defaultdict(dict)
    attempts = []
    for path in sorted((HERE / "runs").glob("*/preparation-stall.json")):
        attempts.append(dict(run=path.parent.name, attempt="preparation", status="interrupted",
                             error="Host volume full during preparation. No measured wave."))
    for path in sorted((HERE / "runs").glob("*/attempt-*/status.json")):
        status = json.loads(path.read_text())
        attempts.append(dict(run=path.parents[1].name, attempt=path.parent.name,
                             status=status["status"], error=attempt_error(path, status)))
        if status["status"] != "finished":
            continue
        stats, hashes = inspect(path)
        group = completed[stats["design_key"]]
        verify(stats["policy"] not in group, "Duplicate completed trial")
        group[stats["policy"]] = stats, hashes
        print(stats["concurrency"], stats["policy"], "return-first s", stats["sum_return_first_us"] / 1e6,
              "multi/plans", stats["multi_missing"], stats["solver_calls"], "max missing", stats["peak_missing"],
              "errors", stats["control_errors"], "GETs", stats["timed_gets"])
    if attempts:
        output("attempts.csv", attempts)
    if completed:
        output("summary.csv", [stats for g in completed.values() for stats, _ in g.values()])
    pairs, candidates = [], []
    for group in completed.values():
        base, extra = comparisons(group)
        pairs.extend(base)
        candidates.extend(extra)
    if pairs:
        output("pairs.csv", pairs)
    if candidates:
        output("candidate_pairs.csv", candidates)


if __name__ == "__main__":
    main()
