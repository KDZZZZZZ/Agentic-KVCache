"""Audit completed 1.5B runs and separate scheduling opportunities from API outcomes."""
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import sys

from summarize import p95, rows, write_csv

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def compare_plans(client, host_tokens):
    """Compare decisions on fixed logged inputs. No closed-loop performance estimate."""
    sys.path.insert(0, str(HERE.parent / "cpu"))
    try:
        from refresh_eval import original, prefix_solver
    finally:
        sys.path.remove(str(HERE.parent / "cpu"))
    delta = next(e["delta_us"] for e in client if e["event"] == "arguments")
    page_tokens = next(e["protocol"]["prefix"]["page_size"] for e in client if e["event"] == "discovery")
    cap = host_tokens // page_tokens
    changed = 0
    for e in client:
        if e["event"] != "plan":
            continue
        old = original.solve_with_prefixes(e["jobs"], cap, delta)
        if list(old.order) != e["order"] or list(old.keep) != e["keep"]:
            raise ValueError("Frozen solver did not reproduce the recorded GPU plan")
        new = prefix_solver.solve_with_prefixes(e["jobs"], cap, delta)
        changed += (new.order, new.keep) != (old.order, old.keep)
    return changed


def audit(r):
    directory = HERE / "runs" / r["run_id"]
    attempt = directory / r["attempt"]
    design = json.loads((directory / "design.json").read_text())
    bundle = HERE.parent / "data/gpu" / (r["pack"] + ".json.gz")
    if design["bundle_sha256"] != sha256(bundle.read_bytes()).hexdigest():
        raise ValueError(f"Changed workload {bundle}")
    with gzip.open(bundle, "rt") as f:
        sessions = json.load(f)[:int(r["concurrency"])]
    expected = {(s["sid"], i): (len(t["ids"]), t["output"])
                for s in sessions for i, t in enumerate(s["turns"])}
    client = list(rows(attempt / "client.jsonl"))
    requests = [e for e in client if e["event"] == "request"]
    observed = {(e["sid"], e["turn"]): (e["input_tokens"], e["output_tokens"]) for e in requests}
    if expected != observed or len(requests) != len(expected) or int(r["request_errors"]):
        raise ValueError(f"Request coverage failed in {attempt}")
    if any(not e["due_us"] <= e["sent_us"] <= e["first_us"] <= e["last_us"] for e in requests):
        raise ValueError(f"Inconsistent client timestamps in {attempt}")
    warm = next(e["at_us"] for e in client if e["event"] == "warm_state")
    maps, gets = 0, []
    for e in rows(attempt / "engine-io.jsonl"):
        if e["event"] == "p3b_request_rows":
            if not e["valid"]:
                raise ValueError(f"Invalid CPU row mapping in {attempt}")
            maps += 1
        if e["event"] == "file_read" and e["at_ns"] // 1000 >= warm:
            if e["logical_bytes"] != int(r["page_bytes"]):
                raise ValueError(f"Unexpected page bytes in {attempt}")
            gets.append((e["at_ns"] - e["start_ns"]) / 1e6)
    if maps == 0 or len(gets) != int(r["timed_gets"]):
        raise ValueError(f"Engine telemetry mismatch in {attempt}")
    plans = [e["jobs"] for e in client if e["event"] == "plan"]
    sent = {e["message_id"]: e for e in client if e["event"] == "action_submit"}
    outcomes = Counter()
    for e in client:
        if e["event"] != "action_end" or e["at_us"] < warm:
            continue
        op = e["kind"]
        if op == "pin":
            op += "_" + sent[e["message_id"]]["details"]["mode"]
        update = e["update"]
        outcomes[op, update["status"], update.get("code", "")] += 1
    key = {k: r[k] for k in ("phase", "pack", "tier", "policy", "attempt")}
    info = dict(**key, requests=len(requests), restores=int(r["restores_measured"]), row_changes=maps,
                gets=len(gets), median_get_ms=median(gets) if gets else None, plans=len(plans),
                multi_job_plans=sum(len(jobs) > 1 for jobs in plans),
                multi_missing_plans=sum(sum(n > hot for n, hot, *_ in jobs) > 1 for jobs in plans),
                partial_keep_plans=sum(any(0 < k < job[1] for k, job in zip(e["keep"], e["jobs"]))
                                       for e in client if e["event"] == "plan"),
                queue_ms=r["mean_queue_ms"], return_to_first_ms=r["mean_return_to_first_ms"],
                queue_samples=r["requests_with_queue_time"])
    detail = [dict(**key, operation=op, status=status, code=code, count=count)
              for (op, status, code), count in sorted(outcomes.items())]
    hashes = {(e["sid"], e["turn"]): e["output_sha"] for e in requests}
    info["changed_by_guard"] = (compare_plans(client, int(r["host_pool_tokens"]))
                                if r["policy"] == "Ours" else None)
    times = [(e["first_us"] - e["due_us"]) / 1000 for e in requests if e["turn"]]
    return info, detail, hashes, times


def main():
    with (RESULTS / "runs.csv").open() as f:
        runs = [r for r in csv.DictReader(f) if r["phase"] in ("pilot", "formal")]
    info, actions, comparisons, output_checks = [], [], [], []
    groups = defaultdict(dict)
    outputs = {}
    pooled = defaultdict(list)
    for r in runs:
        stat, detail, hashes, times = audit(r)
        info.append(stat)
        actions.extend(detail)
        if r["phase"] == "formal":
            group = groups[r["pack"], r["tier"]]
            if r["policy"] in group:
                raise ValueError("Duplicate completed cell")
            group[r["policy"]] = r
            outputs[r["run_id"]] = hashes
            pooled[r["policy"]].extend(times)
    for (pack, tier), group in sorted(groups.items()):
        if "A" not in group:
            continue
        native = outputs[group["A"]["run_id"]]
        for policy, row in group.items():
            observed = outputs[row["run_id"]]
            if native.keys() != observed.keys():
                raise ValueError("Request identities differ within GPU comparison")
            different = [k for k in native if native[k] != observed[k]]
            output_checks.append(dict(pack=pack, tier=tier, policy=policy, requests=len(native),
                                      changed=len(different), changed_restores=sum(k[1] > 0 for k in different),
                                      same_lengths=row["token_lengths_sha256"] == group["A"]["token_lengths_sha256"],
                                      same_lcp=row["prior_lcp_sha256"] == group["A"]["prior_lcp_sha256"]))
        if "Ours" not in group:
            continue
        a, ours = group["A"], group["Ours"]
        key = dict(pack=pack, tier=tier, policies=len(group),
                   same_warm=a["warm_sha256"] == ours["warm_sha256"],
                   same_output=a["output_sha256"] == ours["output_sha256"],
                   same_prefix=a["prior_lcp_sha256"] == ours["prior_lcp_sha256"])
        for metric in ("mean_return_to_first_ms", "p95_return_to_first_ms", "mean_client_ttft_ms",
                       "mean_queue_ms", "mean_session_jct_s", "generated_tokens_per_s", "timed_gets"):
            base, measured = float(a[metric]), float(ours[metric])
            comparisons.append(dict(**key, metric=metric, A=base, Ours=measured,
                                    change_pct=(measured/base-1)*100 if base else None))
    summary = []
    for policy, samples in sorted(pooled.items()):
        cells = [r for r in runs if r["phase"] == "formal" and r["policy"] == policy]
        totals = {k: sum(int(r[k]) for r in cells) for k in
                  ("timed_gets", "control_errors", "request_errors", "completed_prefetches")}
        averages = {k: mean(float(r[k]) for r in cells) for k in
                    ("mean_queue_ms", "mean_client_ttft_ms", "mean_session_jct_s", "generated_tokens_per_s")}
        summary.append(dict(policy=policy, cells=len(cells), restores=len(samples),
                            mean_return_to_first_ms=mean(samples), pooled_p95_ms=p95(samples),
                            **averages, **totals))
    for name, data in (("audit", info), ("actions", actions), ("vs_native", comparisons),
                       ("output_checks", output_checks), ("formal_summary", summary)):
        if data:
            write_csv(RESULTS / f"{name}.csv", data)
    print(f"Checked {len(info)} trials, {sum(r['requests'] for r in info)} requests, "
          f"{sum(r['restores'] for r in info)} restores.")


if __name__ == "__main__":
    main()
