"""Offline decision differences on fixed Ours traces. No simulated or GPU speedups."""
import argparse
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import engine as lab  # noqa: E402
import methods  # noqa: E402
from p3b_scale import backend  # noqa: E402
from p3b_scale.demand import check_global  # noqa: E402

CANDIDATES = (
    "Robust-Cut", "Robust-Open", "Robust-Immediate", "Due-Plain", "Due-Short", "Due-Robust",
    "Due-Exchange", "Tie-Release", "Tie-Adjacent", "Pair-Reserve", "Regret-Read", "Regret-Batch",
    "Regret-Commit", "Regret-Clock", "Clock-Prefix", "Clock-Slack", "Regret-Prefetch", "Release-Vector",
)


def snapshot(event, delta):
    """Validate both full P1 decisions and the owner's projection onto executable reads."""
    if event["policy"] != "Ours":
        raise ValueError("Expected Ours snapshots")
    owner = event["event"] == "p3b_rank"
    if owner and "global_plan" not in event:
        raise ValueError("Owner lacks a full planning snapshot")
    logged = event["global_plan"] if owner else event
    jobs = tuple(map(tuple, logged["jobs"]))
    cap = event["capacity" if owner else "planning_cap"]
    reference = methods.decide("Ours", jobs, cap, delta)
    ready = set()
    if owner:
        check_global.replay(event, "Ours", delta, lambda *_: reference)
        eligible = set(event["sids"])
        ready = {i for i, sid in enumerate(logged["sids"]) if sid in eligible}
    elif any(tuple(logged[k]) != tuple(getattr(reference, k)) for k in ("order", "keep", "delay")):
        raise ValueError("Client plan diverged from P1")
    return jobs, cap, delta, reference, ready


def compare(cases, decide):
    orders = heads = keeps = delays = changed = 0
    decisions = []
    for jobs, cap, delta, ref, ready in cases:
        result = backend.validated(decide, jobs, cap, delta)
        order, keep, delay = map(tuple, (result.order, result.keep, result.delay))
        decisions.append((order, keep, delay))
        orders += order != tuple(ref.order)
        keeps += keep != tuple(ref.keep)
        delays += delay != tuple(ref.delay)
        changed += decisions[-1] != (tuple(ref.order), tuple(ref.keep), tuple(ref.delay))
        if ready:
            heads += next(i for i in order if i in ready) != next(i for i in ref.order if i in ready)
    # The client does not see the owner's executable set. Leave this comparison blank.
    return dict(snapshots=len(cases), changed=changed, order_diff=orders,
                executable_head_diff=heads if cases[0][-1] else None, keep_diff=keeps, delay_diff=delays,
                decisions_sha256=lab.digest(decisions))


def screen(attempt):
    design_path, status_path = attempt.parent / "design.json", attempt / "status.json"
    design = json.loads(design_path.read_text(encoding="utf-8"))
    status = json.loads(status_path.read_text(encoding="utf-8"))
    row = design["row"]
    if (status["status"] != "finished" or status["row"] != row or row["policy"] != "Ours"
            or row["planner_sha256"] != lab.sources("Ours") or design["batch"] != 16):
        raise ValueError("Expected a finished Ours wave with matching P1 sources and 16-page batches")
    logs = {"plan": attempt / "client.jsonl", "p3b_rank": attempt / "engine-io.jsonl"}
    inputs = lab.digest({p.name: lab.sha(p) for p in (design_path, status_path, *logs.values())})
    evaluator = lab.digest({p.name: lab.sha(p) for p in
                            (Path(__file__), Path(backend.__file__), Path(check_global.__file__))})
    for kind, path in logs.items():
        with path.open(encoding="utf-8") as stream:
            cases = [snapshot(e, design["config"]["page_us"]) for e in map(json.loads, stream)
                     if e["event"] == kind]
        if not cases:
            raise ValueError(f"Missing {kind} snapshots")
        for name in CANDIDATES:
            plugin = lab.LAB / "planners" / f"{name}.py"
            sources = lab.sources(name, plugin)
            decide = lab.plugin(plugin, sources[lab.relative(plugin)]).decide
            yield dict(run=row["run_id"], attempt=attempt.name, event=kind, candidate=name,
                       **compare(cases, decide), inputs_sha256=inputs, evaluator_sha256=evaluator,
                       sources_sha256=lab.digest(sources))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".csv":
        parser.error("Use a separate CSV file for --output")
    rows = list(screen(args.attempt))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
