"""Replay the initial planner inputs under the paper model and P1's single read lane."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from p3b_scale import report  # noqa: E402
import methods  # noqa: E402
import page  # noqa: E402
import simulator  # noqa: E402


def first_overload(jobs, delta):
    """Necessary bandwidth test even with unlimited space and no evictions."""
    pages = requests = 0
    for n, r, due, _ in sorted(jobs, key=lambda j: j[2]):
        if n > r:
            pages += n - r
            requests += 1
            if pages * delta > due:
                return requests, pages, pages * delta, due
    return None


def opening(root, n, name):
    paths = root.glob(f"test1_{n}_*_{name}/attempt-*/status.json")
    path, = [p for p in paths if json.loads(p.read_text())["status"] == "finished"
             and json.loads((p.parents[1] / "design.json").read_text()).get("dispatch") == "overlap-v1"]
    stats, _ = report.inspect(path)
    design = json.loads((path.parents[1] / "design.json").read_text())
    events = list(report.rows(path.with_name("client.jsonl")))
    waits = {e["sid"]: e for e in events if e["event"] == "tool_wait"}
    anchor, = {w["start_us"] for w in waits.values()}
    plan = next(e for e in events if e["event"] == "plan")
    # Restore the common time origin. Planning/observation costs are not on P1's event clock.
    inputs = [(sid, a, b, waits[sid]["due_us"] - anchor, u)
              for sid, (a, b, _, u) in zip(plan["session_ids"], plan["jobs"], strict=True)]
    report.verify(stats["first_pending"] == n and stats["warm_jobs"] == len(inputs)
                  and stats["warm_missing"] == sum(a > b for _, a, b, _, _ in inputs), "Partial first plan")
    submitted = [e for e in events if e["event"] == "action_submit"]
    read = next(e for e in submitted if e["kind"] == "prefetch")
    end, = [e for e in events if e["event"] == "action_end" and e["message_id"] == read["message_id"]]
    timing = dict(n=n, policy=name, first_submit_us=read["at_us"] - anchor,
                  first_ack_us=end["at_us"] - anchor, first_status=end["update"]["status"],
                  target_due_us=waits[read["sid"]]["due_us"] - anchor,
                  second_snapshot_us=stats["second_snapshot_us"], second_missing=stats["second_missing"],
                  prefetch_submits=sum(e["kind"] == "prefetch" for e in submitted),
                  pin_submits=sum(e["kind"] == "pin" for e in submitted),
                  before_second=sum(w["due_us"] - anchor <= stats["second_snapshot_us"] for w in waits.values()))
    return (inputs, stats["host_pool_tokens"] // 64, design["config"]["page_us"], design["batch"]), timing


def replay(n, inputs, capacity, delta, batch):
    jobs = [(a, b, w, u) for _, a, b, w, u in inputs]
    order = sorted(range(len(jobs)), key=lambda i: jobs[i][2])
    edd = page.fixed(jobs, capacity, order, delta)
    proposed = methods.decide("Ours", jobs, capacity, delta)
    ours = page.fixed(jobs, capacity, proposed.order, delta)
    certificate = first_overload(jobs, delta)
    if certificate:
        report.verify(edd.cost > 0, "Invalid bandwidth witness")
    requests, pages, read_us, due_us = certificate or ("", "", "", "")
    for policy in ("Ours", "MDD-Base", "TripleKV-Oracle"):
        # P3b has no measured hold duration for the counterfactual CPU executor.
        traces = [[simulator.Turn(a, w, u, u)] for a, _, w, u in jobs]
        s = simulator.simulate(traces, capacity, delta, policy, batch=batch, mode="soft",
                               profile="paired", initial=[b for _, b, _, _ in jobs])
        report.verify(s["recoveries"] == len(jobs) and s["peak_pages"] <= capacity, "Invalid CPU replay")
        yield dict(n=n, jobs=len(jobs), missing=sum(a > b for a, b, _, _ in jobs),
                   missing_pages=sum(a - b for a, b, _, _ in jobs), capacity=capacity, delta_us=delta,
                   use_us=jobs[0][3] if len({j[3] for j in jobs}) == 1 else "varies",
                   prefix_requests=requests, prefix_pages=pages, required_us=read_us, deadline_us=due_us,
                   edd_F_us=edd.cost, ours_F_us=ours.cost, zero_feasible=edd.cost == 0, policy=policy,
                   **{key: s[key] for key in ("J_us", "replans", "read_pages", "evicted_pages")})


def main():
    timings, simulations = [], []
    for n in (64, 128):
        args = None
        for label in (("original", "reverse") if n == 128 else ("original",)):
            root = HERE / "runs" if label == "original" else HERE / "runs/reverse/runs"
            for name in ("Ours", "MDD-Base", "TripleKV-Oracle"):
                snapshot, timing = opening(root, n, name)
                report.verify(args is None or args == snapshot, f"Different initial snapshot: {n} {name}")
                args = snapshot
                timings.append(dict(run=label, **timing))
        if args is None:
            raise ValueError(f"No opening snapshot at {n}")
        simulations.extend(replay(n, *args))
    report.output("initial_replay.csv", simulations)
    report.output("dispatch_timing.csv", timings)


if __name__ == "__main__":
    main()
