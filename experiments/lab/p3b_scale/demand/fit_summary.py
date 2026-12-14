"""Check cross-version inputs and report actual admission alongside the unchanged native gate."""
import csv
import json
from pathlib import Path
import sys
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from p3b_scale.demand import matrix, parity, pressure, publication  # noqa: E402
from p3b_scale.demand.verify_owner import require  # noqa: E402

VERSIONS = (("flight", "0c367d002344"), ("fit", "d92362194d9b"),
            ("coordinated", "9ecf33f2a765"), ("coordinated", "89c9d0f5da7c"))
DEVICE = (("device_retire", "0550c9edb054"), ("device_retire", "fbbcae7fcad9"))


def split_opening(events, gpu, row):
    """Partition by pre-wave tier only. A later eviction must not move a session."""
    require(set(events) == set(range(len(gpu))), "Incomplete session identities")
    groups: dict[str, list] = {"cold": [], "host": [], "gpu": []}
    for i, e in events.items():
        total, missing = int(e["prefix_pages"]), int(e["warm_missing_pages"])
        require(0 <= gpu[i] <= total - missing <= total and 0 <= int(e["cached_tokens"]) <= total * parity.PAGE,
                "Invalid opening or recovery coverage")
        group = "cold" if missing else ("gpu" if gpu[i] == total else "host")
        groups[group].append(e)
    for label, members in groups.items():
        row[label + "_count"] = len(members)
        row[label + "_pages"] = sum(int(e["completed_pages"]) for e in members)
        row[label + "_incomplete"] = sum(int(e["cached_tokens"]) < int(e["prefix_pages"]) * parity.PAGE
                                         for e in members)
        for name, column in (("gate", "gate_before_first_admit_us"), ("admit", "first_admit_us")):
            row[f"{label}_{name}_s"] = sum(float(e[column]) - float(e["due_us"]) for e in members) / 1e6
    require(row["cold_count"] + row["host_count"] == row["cohort"], "Opening cohort changed")
    for metric in ("gate_s", "admit_s"):
        partial = row["cold_" + metric] + row["host_" + metric]
        require(abs(partial - row[metric]) < 1e-6
                and abs(partial + row["gpu_" + metric] - row["full_" + metric]) < 1e-6,
                "Opening partition does not reconcile")


def collect(versions=VERSIONS):
    reference = None
    records, cold = [], []
    for version, key in versions:
        folder = matrix.SCALE / version
        paired, = (r for r in matrix.read(folder, "metrics_pairs") if r["design_key"] == key
                   and r["policy"] == "Ours" and r["control"] == "MDD-Base")
        require(paired["eligible"] == "True", "Unverified Ours/MDD pair")
        for run, policy in ((paired["run_id"], "Ours"), (paired["ref_run_id"], "MDD-Base")):
            wave, = (r for r in matrix.read(folder, "metrics") if r["run_id"] == run)
            part, = (r for r in matrix.read(folder, "parity") if r["run_id"] == run and r["scope"] == "visible")
            require(wave["design_key"] == key == part["design_key"] and not wave["lane_error"]
                    and wave["policy"] == policy == part["policy"]
                    and all(int(wave[k]) == 0 for k in ("control_exceptions", "obsolete_issues",
                                                         "inference_queue_count", "control_queue_count")),
                    "Unverified execution or connector queue")
            raw = matrix.SCALE / "runs" / version / run
            design = json.loads((raw / "design.json").read_bytes())
            require(design.pop("row")["run_id"] == run and design.pop("repeat") == int(wave["repeat"]),
                    "Result does not match design")
            for feature in ("fit_admission", "coordinated", "device_retire"):
                design.pop(feature, None)
                design["source"].pop(feature, None)
            trial = raw / wave["attempt"]
            with (trial / "client.jsonl").open(encoding="utf8") as stream:
                client = [e for e in map(json.loads, stream) if e["event"] in {"warm_state", "tool_wait", "action_end"}]
            waits = [e for e in client if e["event"] == "tool_wait"]
            anchor, = {e["start_us"] for e in waits}
            warm, = (e["coverage"] for e in client if e["event"] == "warm_state")
            opening = (design, [(e["sid"], warm[e["sid"]], e["due_us"] - anchor) for e in waits])
            if reference is None:
                reference = opening
            require(len(waits) == len(warm) == len({e["sid"] for e in waits}) == 256 and reference == opening,
                    "Warm coverage or frozen design changed")
            with (trial / "engine-io.jsonl").open(encoding="utf8") as stream:
                commits = {e["op_id"]: e for e in map(json.loads, stream) if e["event"] == "p3b_publish"}
            matches = [e for e in matrix.read(folder, "events") if e["run_id"] == run]
            events = {int(e["session"]): e for e in matches}
            require(len(matches) == len(events) == len(waits)
                    and all(int(events[i]["due_us"]) == e["due_us"] - anchor for i, e in enumerate(waits)),
                    "Missing, repeated or misaligned request event")
            reads: dict[int, list] = defaultdict(list)
            for r in matrix.read(folder, "reads"):
                if r["run_id"] == run:
                    reads[int(r["session"])].append(r)
            published = {i: commits[int(reads[i][0]["op_id"])]["at_ns"] / 1000 - anchor
                         for i, e in events.items() if publication.eligible(e, reads[i], commits, anchor) is not None}
            cold.append((events, published))
            codes = [e["update"]["code"] for e in client if e["event"] == "action_end"
                     and e["update"]["status"] != "completed"]
            records.append(dict(version=version, design=key, repeat=wave["repeat"], policy=wave["policy"],
                                cohort=int(part["cpu_jobs"]), gate_s=float(part["gpu_due_gate_us"]) / 1e6,
                                admit_s=float(part["gpu_due_admit_us"]) / 1e6,
                                first_check_queue_s=float(part["gpu_enqueue_check_us"]) / 1e6,
                                full_gate_s=float(wave["sum_due_gate_ready_s"]),
                                full_admit_s=float(wave["sum_due_first_admit_s"]),
                                pages=wave["sum_read_pages"], timely=wave["timely_full_transfer"],
                                lost=wave["protected_losses"], rank_ms=float(wave["rank_elapsed_us"]) / 1000,
                                pair_outputs_differ=paired["outputs_differ"],
                                deferred_codes=json.dumps(codes), run_id=run))
            gpu = [parity.extent(warm[e["sid"]]["gpu"]) // parity.PAGE for e in waits]
            split_opening(events, gpu, records[-1])
    # Use a single intersection for all versions. A shift in coverage must not
    # move the endpoints of the publication-to-first-check comparison.
    shared = set.intersection(*(set(p) for _, p in cold))
    require(shared, "No jointly verified publications")
    for i, record in enumerate(records):
        events, pubs = cold[i]
        other, other_pubs = cold[i ^ 1]
        before = after = to_publish = 0.
        for j in sorted(shared):
            start = max(pubs[j], other_pubs[j], float(events[j]["first_enqueue_us"]), float(other[j]["first_enqueue_us"]))
            seg = pressure.gate_parts(events[j], pubs[j], start)
            before += seg["common_before_check"]
            after += seg["common_after_check"]
            to_publish += seg["to_publish"]
        record.update(shared=len(shared), omitted=json.dumps(sorted(j for j, e in events.items()
                      if int(e["warm_missing_pages"]) and j not in shared)), publish_s=to_publish / 1e6,
                      common_before_check_s=before / 1e6, common_to_gate_s=(before + after) / 1e6)
    return records


def write(name, versions):
    rows = collect(versions)
    with (matrix.SCALE / name / "comparison.csv").open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    # Do not shrink the original publication intersection when a new run
    # includes a partial cache hit. Report the second intersection separately.
    write("coordinated", VERSIONS)
    write("device_retire", VERSIONS[-2:] + DEVICE)
