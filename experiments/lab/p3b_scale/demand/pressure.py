"""Diagnose deadline pressure in the frozen P3b comparison, without changing any score."""
import bisect
from collections import Counter, defaultdict
import csv
import gzip
from itertools import accumulate
import json
from pathlib import Path
import sys
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from p3b_scale.demand import coverage, matrix, parity, publication  # noqa: E402

TABLES = matrix.SCALE / "flight"
RUNS = matrix.SCALE / "runs/flight"


def lower_bound(jobs, service):
    """Integral of the fewest necessarily unfinished due prefixes at each instant.

    Jobs are (due_us, missing_pages). Reallocate *all* completed page slots
    freely at each t, even across requests, with no memory or publication cost.
    For a fixed completion curve, the k cheapest due prefixes cannot all finish
    before the slot for their cumulative page count. Integrate up to the next
    deadline, then forget the allocation. This relaxation need not be attainable.
    """
    if (not jobs or any(d < 0 or p <= 0 for d, p in jobs) or len(service) < sum(p for d, p in jobs)
            or service[0] < 0 or any(b < a for a, b in zip(service, service[1:]))):
        raise ValueError("Invalid page demand or incomplete service curve")
    ordered = sorted(jobs)
    work: list[int] = []
    area = peak = 0
    for i, (due, cost) in enumerate(ordered):
        bisect.insort(work, cost)
        stop = ordered[i + 1][0] if i + 1 < len(ordered) else service[-1]
        area += sum(max(0, min(service[k - 1], stop) - due) for k in accumulate(work))
        peak = max(peak, sum(work) - bisect.bisect_right(service, due))
    return area, peak


def partition(lane, targets):
    """Split each observed wait into disjoint intervals, summed over target sessions."""
    if any(a < 0 or a >= b or (i and lane[i - 1][1] > a) for i, (a, b, _) in enumerate(lane)):
        raise ValueError("Not a serial transfer lane")
    parts: Counter = Counter()
    for due, end, published in targets:
        if published < end:
            raise ValueError("Host published before its transfer ended")
        gap = max(0, end - due)
        for a, b, group in lane:
            busy = max(0, min(end, b) - max(due, a))
            parts[group] += busy
            gap -= busy
        parts["gap"] += gap
        parts["publish"] += max(0, published - max(due, end))
    return parts


def gate_parts(event, published, common):
    """Observed gate wait and a separate residual starting when both runs were published and queued."""
    due, entry, first, gate = (float(event[k]) for k in
                               ("due_us", "first_enqueue_us", "first_check_us", "gate_before_first_admit_us"))
    start = max(due, published)
    if not due <= entry <= first <= gate or start > gate or common < max(start, entry):
        raise ValueError("Inconsistent paired publication or gate clocks")
    return dict(to_publish=start - due, before_entry=max(0, entry - start),
                before_check=max(0, first - max(start, entry)), after_check=gate - max(first, start),
                common_before_check=max(0, first - common), common_after_check=max(0, gate - max(first, common)))


class GateWave(NamedTuple):
    row: dict
    events: dict
    published: dict
    shared: set
    ids: list


def compare_gates(pair: dict[str, GateWave]):
    """Keep the five-policy intersection separate from the larger two-policy intersection."""
    left, right = pair["Ours"], pair["MDD"]
    paired = left.published.keys() & right.published.keys()
    if left.shared != right.shared or not left.shared <= paired or left.ids != right.ids:
        raise ValueError("Inconsistent comparison sets")
    common = {i: max(max(wave.published[i], float(wave.events[i]["first_enqueue_us"]))
                     for wave in (left, right)) for i in paired}
    for scope, indexes in (("five", left.shared), ("pair", paired)):
        for row, events, published, _, ids in (left, right):
            totals: Counter = Counter()
            for i in sorted(indexes):
                totals.update(gate_parts(events[i], published[i], common[i]))

            def elapsed(group):
                return sum(float(events[i]["gate_before_first_admit_us"]) - int(events[i]["due_us"])
                           for i in sorted(group))

            ready = elapsed(indexes)
            cold = {i for i in ids if int(events[i]["warm_missing_pages"])}
            if (abs(ready - sum(totals[k] for k in ("to_publish", "before_entry", "before_check", "after_check")))
                    > .01 or abs(elapsed(ids) - row["ready_s"] * 1e6) > .01):
                raise ValueError("Unbalanced publication-to-gate decomposition")
            yield dict(n=row["n"], policy=row["policy"], scope=scope, matched=len(indexes),
                       initial=len(cold), omitted=json.dumps(sorted(cold - indexes)), ready_s=ready / 1e6,
                       **{k + "_s": v / 1e6 for k, v in totals.items()},
                       remaining_cold_s=elapsed(cold - indexes) / 1e6, host_s=elapsed(set(ids) - cold) / 1e6,
                       cohort_ready_s=row["ready_s"], run_id=row["run_id"])


def measure(row, wave, pub, events, reads):
    run = RUNS / row["run_id"]
    design = json.loads((run / "design.json").read_bytes())
    bundle = matrix.SCALE / "inputs" / (design["pack"] + ".json.gz")
    if parity.lab.sha(bundle) != design["bundle_sha256"]:
        raise ValueError("Input drift")
    raw = run / wave["attempt"]
    with (raw / "client.jsonl").open(encoding="utf8") as stream:
        client = [e for e in map(json.loads, stream) if e["event"] in
                  {"tool_wait", "warm_state", "discovery", "owner_parity"}]
    jobs, ids, state = parity.opening(design, json.loads(gzip.decompress(bundle.read_bytes())), client)
    origin, = {e["start_us"] * 1000 for e in client if e["event"] == "tool_wait"}
    with (raw / "engine-io.jsonl").open(encoding="utf8") as stream:
        engine = [e for e in map(json.loads, stream) if e["event"] in {"file_read", "p3b_publish"}
                  and e["at_ns"] >= origin]
    service = sorted((e["at_ns"] - origin) / 1000 for e in engine if e["event"] == "file_read")
    commits = {e["op_id"]: (e["at_ns"] - origin) / 1000 for e in engine if e["event"] == "p3b_publish"}
    initial = {i: (int(e["due_us"]), int(e["warm_missing_pages"])) for i, e in events.items()
               if int(e["warm_missing_pages"])}
    shared = initial.keys() - set(json.loads(pub["excluded_sessions"]))
    eligible = initial.keys() - set(json.loads(pub["unavailable_for_policy"]))
    if (len(events) != row["n"] or len(ids) != row["cohort"] or len(shared) != pub["shared"]
            or initial != {i: (d, n - h) for i, (n, h, d, _) in zip(ids, jobs, strict=True) if n > h}
            or len(service) != row["read_pages"]):
        raise ValueError("Unmatched cohort or file read count")
    lane, targets = [], {}
    pages: Counter = Counter()
    for r in sorted(reads, key=lambda x: float(x["start_us"])):
        i = int(r["session"])
        group = "cold" if i in initial else "host" if i in ids else "gpu"
        start, end = float(r["start_us"]), float(r["end_us"])
        if int(r["batches"]) != 1 or int(r["read_pages"]) != int(r["file_reads"]):
            raise ValueError("Expected one measured transfer per read")
        lane.append((start, end, group))
        pages[group] += int(r["read_pages"])
        if i in eligible:
            if i in targets:
                raise ValueError("Ambiguous publication")
            targets[i] = (initial[i][0], end, commits[int(r["op_id"])])
    if targets.keys() != eligible or not shared <= eligible:
        raise ValueError("Missing verified publication")
    parts = partition(lane, [record for i, record in targets.items() if i in shared])
    bound, peak = lower_bound([initial[i] for i in shared], service)
    delta = int(wave["page_us"])
    ideal = coverage.ideal_count([(d, p * delta) for d, p in initial.values()])
    total = sum(parts.values())
    if (abs(total - pub["wait_s"] * 1e6) > .01 or bound > total + .01
            or ideal != int(wave["ideal_from_barrier"]) or sum(pages.values()) != len(service)):
        raise ValueError("Unbalanced service or publication accounting")
    span = lane[-1][1]
    busy = sum(b - a for a, b, _ in lane)
    full = sum(float(e["gate_before_first_admit_us"]) - int(e["due_us"]) for e in events.values())
    result = dict(n=row["n"], design=row["design"], policy=row["policy"], initial=len(initial),
                  due_pages_1s=sum(p for d, p in initial.values() if d <= 1e6),
                  file_pages_1s=bisect.bisect_right(service, 1e6), page_us=delta,
                  ideal=ideal, ideal_pct=100 * ideal / len(initial), actual=row["timely_transfers"],
                  span_s=span / 1e6, busy_s=busy / 1e6, busy_pct=100 * busy / span,
                  shared=len(shared), peak_deficit_pages=peak, floor_s=bound / 1e6,
                  floor_pct=100 * bound / total if total else None, wait_s=pub["wait_s"],
                  **{k + "_s": parts[k] / 1e6 for k in ("cold", "host", "gpu", "gap", "publish")},
                  **{k + "_pages": pages[k] for k in ("cold", "host", "gpu")},
                  cohort_ready_s=row["ready_s"], full_ready_s=full / 1e6, run_id=row["run_id"])
    gates = GateWave(row, events, {i: target[2] for i, target in targets.items()}, shared, ids)
    return result, (jobs, ids, state["visible_capacity"], delta, design["batch"]), gates


def collect():
    with (TABLES / "main.csv").open(encoding="utf8") as src:
        keys = [r["design"] for r in csv.DictReader(src) if r["policy"] == "Ours"]
    rows = matrix.collect(TABLES, RUNS, keys)
    pubs = {(r["n"], r["policy"]): r for r in publication.collect(TABLES, RUNS)}
    waves = {r["run_id"]: r for r in matrix.read(TABLES, "metrics")}
    events: dict[str, dict] = defaultdict(dict)
    reads: dict[str, list] = defaultdict(list)
    for e in matrix.read(TABLES, "events"):
        events[e["run_id"]][int(e["session"])] = e
    for r in matrix.read(TABLES, "reads"):
        reads[r["run_id"]].append(r)
    results, sweep = [], []
    pairs: dict[int, dict] = defaultdict(dict)
    openings: dict[int, tuple] = {}
    for row in rows:
        run, n, name = row["run_id"], row["n"], row["policy"]
        result, inputs, gates = measure(row, waves[run], pubs[n, name], events[run], reads[run])
        results.append(result)
        if openings.setdefault(n, inputs) != inputs:
            raise ValueError("Different P1 opening across policies")
        if name not in ("Ours", "MDD"):
            continue
        pairs[n][name] = gates
        jobs, ids, cap, delta, batch = inputs
        for speed in (.5, 1, 2, 4):
            cost = round(delta / speed)
            _, info = parity.replay(jobs, ids, waves[run]["policy"], cap, cost, batch)
            wait = info["cpu_J_us"] / 1e6
            if speed == 1 and abs(wait - row["J_s"]) > 1e-6:
                raise ValueError("P1 baseline changed")
            sweep.append(dict(n=n, design=row["design"], policy=name, bandwidth=speed, page_us=cost,
                              cohort=len(ids), capacity=cap, J_s=wait))
    return results, sweep, [r for n in matrix.SIZES for r in compare_gates(pairs[n])]


if __name__ == "__main__":
    for filename, data in zip(("pressure.csv", "bandwidth.csv", "gate_lag.csv"), collect(), strict=True):
        with (TABLES / filename).open("w", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
        print(filename, len(data))
