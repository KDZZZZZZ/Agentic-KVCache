"""Pair TripleKV and Ours by session, separating initial gaps from reported hits."""
from collections import defaultdict
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from p3b_scale import report  # noqa: E402

TRIPLE = "TripleKV-Oracle"
QUEUE = re.compile(r"ReqTimeStats\(rid=([^,]+),.*?queue_duration=([\d.]+)ms")


def requests(root, n, policy):
    candidates = []
    for path in root.glob(f"test1_{n}_*_{policy}/attempt-*/status.json"):
        design = json.loads((path.parents[1] / "design.json").read_text())
        if (design.get("dispatch") == "overlap-v1" and design["initial"] == "ready"
                and json.loads(path.read_text())["status"] == "finished"):
            candidates.append(path)
    path, = candidates
    stats, hashes = report.inspect(path)
    events = list(report.rows(path.with_name("client.jsonl")))
    warm, = [e["coverage"] for e in events if e["event"] == "warm_state"]
    anchor, = {e["start_us"] for e in events if e["event"] == "tool_wait"}
    reads = {e["sid"] for e in events if e["event"] == "action_submit" and e["kind"] == "prefetch"}
    queues = defaultdict(list)
    with path.with_name("server.log").open(encoding="utf8") as f:
        for line in f:
            hit = QUEUE.search(line)
            if hit:
                queues[hit[1]].append(round(float(hit[2]) * 1000))
    sessions = {}
    for r in events:
        if r["event"] != "request":
            continue
        sid = r["sid"]
        gpu = report.extent(warm[sid]["gpu"])
        covered = report.extent(warm[sid]["gpu"] + warm[sid]["host"])
        total = r["actual_lcp_pages"] * 64
        state = "GPU" if gpu >= total else "host" if covered >= total else "missing"
        meta = r["meta"]
        details = meta.get("cached_tokens_details") or {}
        if details:
            report.verify(sum(details[t] for t in ("device", "host", "storage")) == meta["cached_tokens"],
                          "Inconsistent cache hit accounting")
        storage = "unknown" if "storage" not in details else "yes" if details["storage"] else "no"
        queue, = queues[r["rid"]]
        sessions[sid] = dict(initial=state, gap=r["due_us"] - anchor, total=total,
                             storage=storage, full=meta["cached_tokens"] == total,
                             cached=meta["cached_tokens"], prefetched=sid in reads,
                             first=r["first_us"] - r["due_us"], end=r["last_us"] - r["due_us"],
                             queue=queue, output=hashes[sid])
    report.verify(sum(x["initial"] == "missing" for x in sessions.values()) == stats["warm_missing"],
                  "Different initial missing count")
    return stats, sessions


def summarize(root, n, run):
    a, triple = requests(root, n, TRIPLE)
    b, ours = requests(root, n, "Ours")
    report.verify(a["design_key"] == b["design_key"] and a["warm_sha256"] == b["warm_sha256"]
                  and triple.keys() == ours.keys() and len(ours) == n, "Mismatched sessions")
    groups = defaultdict(list)
    for sid, t in triple.items():
        o = ours[sid]
        report.verify(all(t[k] == o[k] for k in ("initial", "gap", "total")), "Input mismatch")
        for dimension, label in (
            ("all", "all"), ("initial", t["initial"]),
            ("storage_T_O", f"{t['storage']}/{o['storage']}"),
            ("full_T_O", f"{t['full']}/{o['full']}"),
            ("output", "same" if t["output"] == o["output"] else "different"),
            ("proactive_read", "either" if t["prefetched"] or o["prefetched"] else "neither"),
        ):
            groups[dimension, label].append((t, o))
    for (dimension, label), pairs in sorted(groups.items()):
        row = dict(n=n, run=run, design=a["design_key"], dimension=dimension, group=label,
                   sessions=len(pairs), triple_faster=sum(t["first"] < o["first"] for t, o in pairs))
        for i, prefix in enumerate(("triple", "ours")):
            sample = [pair[i] for pair in pairs]
            for metric in ("first", "end", "queue"):
                row[f"{prefix}_{metric}_us"] = sum(v[metric] for v in sample)
            row[f"{prefix}_storage"] = sum(v["storage"] == "yes" for v in sample)
            row[f"{prefix}_missing_details"] = sum(v["storage"] == "unknown" for v in sample)
            row[f"{prefix}_short_prefix"] = sum(not v["full"] for v in sample)
            row[f"{prefix}_uncached_tokens"] = sum(v["total"] - v["cached"] for v in sample)
        for metric in ("first", "end", "queue"):
            row[f"ours_minus_triple_{metric}_us"] = row[f"ours_{metric}_us"] - row[f"triple_{metric}_us"]
        yield row


if __name__ == "__main__":
    rows = [row for n, label, root in ((64, "original", HERE / "runs"), (128, "original", HERE / "runs"),
                                      (128, "reverse", HERE / "runs/reverse/runs"))
            for row in summarize(root, n, label)]
    report.output("residency.csv", rows)
