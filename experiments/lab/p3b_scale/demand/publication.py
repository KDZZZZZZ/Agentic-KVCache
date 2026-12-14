"""Diagnostic only. Compare complete, observable host publications on a common cold set."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from p3b_scale.demand import matrix  # noqa: E402


def eligible(event, reads, publications, anchor):
    """Do not impute a zero for a missing publication or engine recomputation."""
    missing = int(event["warm_missing_pages"])
    if missing <= 0 or len(reads) != 1 or int(event["cached_tokens"]) != 64 * int(event["prefix_pages"]):
        return None
    read, = reads
    op = int(read["op_id"])
    published = publications.get(op)
    if (published is None or not read["end_us"] or int(read["issued_pages"]) != int(read["completed_pages"])
            or int(read["completed_pages"]) < missing or published["tokens"] != int(read["completed_pages"]) * 64):
        return None
    publish_us = (published["at_ns"] - anchor * 1000) / 1000
    if publish_us < float(read["end_us"]) - .01 or publish_us > float(event["gate_before_first_admit_us"]) + .01:
        return None
    return max(0, publish_us - int(event["due_us"]))


def collect(folder, runs):
    with (folder / "main.csv").open(encoding="utf8", newline="") as src:
        rows = list(csv.DictReader(src))
    events = defaultdict(list)
    reads = defaultdict(list)
    for e in matrix.read(folder, "events"):
        events[e["run_id"]].append(e)
    for r in matrix.read(folder, "reads"):
        reads[r["run_id"], r["session"]].append(r)
    attempts = {r["run_id"]: r["attempt"] for r in matrix.read(folder, "metrics")}
    for n in matrix.SIZES:
        group = [r for r in rows if int(r["n"]) == n]
        if len(group) != 5 or {r["policy"] for r in group} != set(matrix.POLICIES.values()):
            raise ValueError("Missing primary policy")
        cold = None
        values = {}
        for row in group:
            run = row["run_id"]
            path = runs / run / attempts[run]
            with (path / "client.jsonl").open(encoding="utf8") as src:
                anchor, = {e["start_us"] for e in map(json.loads, src) if e["event"] == "tool_wait"}
            with (path / "engine-io.jsonl").open(encoding="utf8") as src:
                publications = {e["op_id"]: e for e in map(json.loads, src) if e["event"] == "p3b_publish"}
            initial = {e["session"]: (e["due_us"], e["warm_missing_pages"], e["prefix_pages"])
                       for e in events[run] if int(e["warm_missing_pages"])}
            if cold is None:
                cold = initial
            if cold != initial or len(cold) != int(row["initial_missing"]):
                raise ValueError("Different initial cohort")
            values[row["policy"]] = {
                e["session"]: wait for e in events[run] if e["session"] in cold and
                (wait := eligible(e, reads[run, e["session"]], publications, anchor)) is not None}
        shared = set.intersection(*(set(vals) for vals in values.values()))
        if not shared or cold is None:
            raise ValueError("No common initial miss with a verified publication")
        for name, vals in values.items():
            times = [vals[i] for i in sorted(shared, key=int)]
            yield dict(n=n, policy=name, initial=len(cold), observable=len(vals), shared=len(shared),
                       published_by_due=sum(t == 0 for t in times), wait_s=round(sum(times) / 1e6, 9),
                       excluded_sessions=json.dumps(sorted(map(int, cold.keys() - shared))),
                       unavailable_for_policy=json.dumps(sorted(map(int, cold.keys() - vals.keys()))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=matrix.SCALE / "flight")
    parser.add_argument("--runs", type=Path, default=matrix.SCALE / "runs/flight")
    args = parser.parse_args()
    results = list(collect(args.tables, args.runs))
    with (args.tables / "publication.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    for item in results:
        print(item["n"], item["policy"], item["shared"], item["published_by_due"], item["wait_s"])
