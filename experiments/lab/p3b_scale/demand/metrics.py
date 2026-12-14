"""Summarize audited P3b tables. No server, GPU or planner is launched.

Times are relative to the shared tool-wait barrier. TTFT and TTLT start at
the individual tool return, JCT at the barrier. Only wave totals enter comparisons.
Gate-ready means the last positive gate observation before first admission.
Gate-blocked and engine queue intervals include requeues and polling delay.
Missing observations are blank, never imputed as zero. Paired gains are
positive for lower latency or higher throughput, blank for a zero reference.
"""
import argparse
from collections import defaultdict
import csv
import json
from math import isfinite
from pathlib import Path

SCALE = Path(__file__).resolve().parents[1]
IDENTITY = ("run_id", "design_key", "dispatch", "n", "policy")
LATENCIES = ("ttft", "ttlt", "jct", "due_first_admit", "due_gate_ready", "gate_blocked",
             "queue", "due_sent", "sent_enqueue", "enqueue_first_admit", "first_admit_first")
RATES = ("req_per_s", "output_tokens_per_s")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def rows(root, name):
    with (root / f"demand_{name}.csv").open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def total(label, values):
    if not values:
        return {}
    check(all(isfinite(t) and t >= -1 for t in values), f"Invalid latency in {label}")
    # The server uses ns, while client timestamps truncate to integer us.
    return {f"sum_{label}_s": round(sum(values) / 1e6, 9)}


def summarize(wave, events, client):
    waits, requests = [], {}
    plans = []
    for e in client:
        if e["event"] == "tool_wait":
            waits.append(e)
        elif e["event"] == "request":
            check(e["sid"] not in requests, "Duplicate client request")
            requests[e["sid"]] = e
        elif e["event"] == "plan":
            plans.append(e["duration_us"])
    anchor, = {w["start_us"] for w in waits}
    n = int(wave["n"])
    check(n == len(events) == len(requests) == len(waits) > 0 and {w["sid"] for w in waits} == requests.keys()
          and sorted(int(e["session"]) for e in events) == list(range(n)), "Incomplete wave")
    values = defaultdict(list)
    outputs = 0
    for e in events:
        w = waits[int(e["session"])]
        r = requests[w["sid"]]
        due, sent, first, last = (r[k] - anchor for k in ("due_us", "sent_us", "first_us", "last_us"))
        check(all(wave[k] == e[k] for k in IDENTITY) and (not e.get("rid") or e["rid"] == r["rid"])
              and w["due_us"] == r["due_us"] and 0 <= due <= sent <= first <= last
              and [int(e[k]) for k in ("due_us", "sent_us", "return_first_us", "return_end_us")]
              == [due, sent, first - due, last - due] and r["output_tokens"] > 0, "Client/event mismatch")
        outputs += r["output_tokens"]
        entry = float(e["first_enqueue_us"])
        for name, value in (("ttft", first - due), ("ttlt", last - due), ("jct", last),
                            ("due_sent", sent - due), ("sent_enqueue", entry - sent)):
            values[name].append(value)
        for name in ("queue", "gate_blocked", "queue_other", "after_ready", "connector_queue",
                     "sent_headers", "headers_enqueue", "transfer", "server_forward", "warm_forward"):
            if e.get(name + "_us") not in (None, ""):
                values[name].append(float(e[name + "_us"]))
        # Legacy tables retain only last admission. It equals first for a single admission.
        admit = e.get("first_admit_us")
        if not admit and int(e["admissions"]) == 1:
            admit = e["last_admit_us"]
        if admit:
            a = float(admit)
            check(entry <= a + 0.001 and a <= first + 1, "Invalid admission")
            values["due_first_admit"].append(a - due)
            values["enqueue_first_admit"].append(a - entry)
            values["first_admit_first"].append(first - a)
            gate = e.get("gate_before_first_admit_us")
            if gate or int(e["admissions"]) == 1:
                ready = float(gate) if gate else a - float(e["after_ready_us"])
                check(entry - 0.001 <= ready <= a + 0.001, "Invalid gate observation")
                values["due_gate_ready"].append(ready - due)
    check(sum(values["ttft"]) == int(wave["sum_return_first_us"])
          and sum(values["ttlt"]) == int(wave["sum_return_end_us"])
          and sum(plans) == int(wave["plan_total_us"]), "Latency totals disagree")
    duration = max(values["jct"]) / 1e6
    check(duration > 0, "Empty timed interval")
    result = {k: wave[k] for k in IDENTITY}
    result.update(wave_s=duration, output_tokens=outputs, req_per_s=n / duration,
                  output_tokens_per_s=outputs / duration)
    for name, samples in values.items():
        if len(samples) == n:
            result.update(total(name, samples))
    result.update(plan_count=len(plans), **total("plan", plans))
    tiers = {tier: int(wave[f"resumed_{tier}_hit_tokens"]) for tier in ("device", "host", "storage")}
    if sum(tiers.values()):
        for tier, tokens in tiers.items():
            result[f"{tier}_share_of_reported_hits_pct"] = tokens * 100 / sum(tiers.values())
    return result


def compare(pair, waves):
    ours, ref = waves[pair["run_id"]], waves[pair["ref_run_id"]]
    check(all(pair[k] == ours[k] == ref[k] for k in ("design_key", "dispatch", "n"))
          and pair["policy"] == ours["policy"] == "Ours" and pair["control"] == ref["policy"] != "Ours"
          and all(pair[k] == "True" for k in ("same_warm", "same_lengths", "same_lcp", "same_pools",
                                             "same_file_count")), "Pair does not match audited waves")
    output = {k: pair[k] for k in (*IDENTITY, "control", "ref_run_id", "outputs_differ", "eligible")}
    output.update(repeat=ours.get("repeat"), source=ours["source"])
    for row, prefix in ((ours, ""), (ref, "ref_")):
        for key, raw in (("sum_ttft_s", "sum_return_first_us"), ("sum_ttlt_s", "sum_return_end_us"),
                         ("sum_jct_s", "sum_jct_us"), ("wave_s", "wave_us")):
            check(round(row[key] * 1e6) == int(pair[prefix + raw]), "Stale pair totals")
    for key in ("wave_s", *RATES, *(f"sum_{name}_s" for name in LATENCIES)):
        if key in ours and key in ref and ref[key]:
            direction = 1 if key in RATES else -1
            output[key + "_gain_pct"] = direction * 100 * (ours[key] - ref[key]) / ref[key]
    return output


def collect(tables, runs):
    attempts = {}
    for a in rows(tables, "attempts"):
        if a["status"] == "finished":
            check(a["run"] not in attempts, "Duplicate successful attempt")
            attempts[a["run"]] = a["attempt"]
    events = defaultdict(list)
    for e in rows(tables, "events"):
        events[e["run_id"]].append(e)
    coverage = {}
    for c in rows(tables, "coverage"):
        check(c["run_id"] not in coverage, "Duplicate coverage")
        coverage[c["run_id"]] = c
    waves = {}
    for wave in rows(tables, "summary"):
        run = wave["run_id"]
        check(run in attempts and run not in waves and not wave.get("lane_error"), "Unaudited or duplicate wave")
        check(run in coverage, f"Missing coverage for {run}, regenerate coverage.py")
        extra = coverage[run]
        check(all(extra[k] == wave[k] for k in IDENTITY) and extra["initial_missing"] == wave["warm_missing"],
              "Coverage and summary disagree")
        with (runs / run / attempts[run] / "client.jsonl").open(encoding="utf-8") as stream:
            derived = summarize(wave, events[run], map(json.loads, stream))
        waves[run] = dict(source=runs.name, attempt=attempts[run], **derived)
        # Keep diagnostic timestamps in the audit tables only.
        waves[run].update({k: v for k, v in {**wave, **extra}.items()
                           if not k.startswith(("first_", "second_", "p90_", "file_read_p"))
                           and not k.endswith("90")})
    check(waves and waves.keys() == events.keys() == coverage.keys(), "Stale or empty audited tables")
    pairs = [compare(p, waves) for p in rows(tables, "pairs") if p["eligible"] == "True"]
    return list(waves.values()), pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", nargs=2, type=Path, metavar=("TABLES", "RUNS"))
    parser.add_argument("--output", type=Path, default=SCALE / "rust")
    args = parser.parse_args()
    sources = args.source or [(SCALE, SCALE / "runs/demand"), (SCALE / "rust", SCALE / "runs/rust")]
    waves, pairs = [], []
    for tables, runs in sources:
        group, matches = collect(tables, runs)
        waves.extend(group)
        pairs.extend(matches)
    check(len({w["run_id"] for w in waves}) == len(waves), "Duplicate input wave")
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, data in (("demand_metrics.csv", waves), ("demand_metrics_pairs.csv", pairs)):
        with (args.output / filename).open("w", newline="", encoding="utf-8") as stream:
            fields = list(dict.fromkeys(k for row in data for k in row))
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
        print(filename, len(data))


if __name__ == "__main__":
    main()
