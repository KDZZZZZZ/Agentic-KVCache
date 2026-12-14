"""Replay completed real-engine snapshots on CPU, timing Python and the full Rust FFI call."""
import argparse
from contextlib import closing
import csv
import json
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

SCALE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCALE.parent))
import methods  # noqa: E402
from p3b_scale.demand import rust_planner  # noqa: E402

POLICIES = ("Ours", "MDD-Base")


def snapshots(attempt, design, kind):
    path = attempt / ("client.jsonl" if kind == "plan" else "engine-io.jsonl")
    delta = design["config"]["page_us"]
    with path.open(encoding="utf-8") as fp:
        for event in map(json.loads, fp):
            if event["event"] != kind:
                continue
            required = ("order", "keep", "delay") if kind == "plan" else ("order", "delta")
            if not all(key in event for key in required):
                raise ValueError(f"Incomplete {kind} in {path}")
            if event["policy"] != design["row"]["policy"] or event.get("delta", delta) != delta:
                raise ValueError(f"Inconsistent policy or delta in {path}")
            capacity = event["planning_cap" if kind == "plan" else "capacity"]
            if "global_plan" in event:
                whole = event["global_plan"]
                # The single-turn MDD comparator restricts its opening order.
                # A new MDD invocation here is only a timing counterfactual.
                event = dict(whole, policy=event["policy"] if event["policy"] == "Ours" else None)
            yield (list(map(tuple, event["jobs"])), capacity, delta), event


def fields(decision):
    return decision.order, decision.keep, decision.delay


def measure(planner, policy, cases, repeats):
    """Warm both implementations, alternate execution order and verify every timed result."""
    functions = (methods.decide, planner)
    for fn in functions:
        fn(policy, *cases[0][0])
    samples: list[list[float]] = [[], []]
    for index, (args, event) in enumerate(cases):
        elapsed: list[list[int]] = [[], []]
        results = [None, None]
        for rep in range(repeats):
            for which in ((0, 1) if (index + rep) % 2 else (1, 0)):
                fn = functions[which]
                start = perf_counter_ns()
                decision = fn(policy, *args)
                duration = perf_counter_ns() - start
                elapsed[which].append(duration)
                results[which] = fields(decision)
            if results[0] != results[1]:
                raise ValueError(f"{policy} disagreement at snapshot {index}: {results}")
            if policy == event["policy"]:
                for name, actual in zip(("order", "keep", "delay"), fields(decision)):
                    # Earlier p3b_rank events recorded only the order.
                    if name in event and tuple(event[name]) != actual:
                        raise ValueError(f"{policy} {name} differs from log at snapshot {index}")
        for times, observations in zip(samples, elapsed):
            times.append(median(observations) / 1_000)
    stats = {}
    for label, values in zip(("python", "rust"), samples):
        stats[f"{label}_sum_us"] = round(sum(values), 4)
    stats["speedup"] = round(sum(samples[0]) / sum(samples[1]), 3)
    return stats


def benchmark(planner, roots, repeats, allowed=None):
    for root in roots:
        count = 0
        for status in sorted(root.glob("*/attempt-*/status.json")):
            if json.loads(status.read_text())["status"] != "finished":
                continue
            attempt = status.parent
            if allowed is not None and (attempt.parent.name, attempt.name) not in allowed:
                continue
            design = json.loads((attempt.parent / "design.json").read_text())
            if design["row"]["policy"] not in POLICIES:
                continue
            for kind in ("plan", "p3b_rank"):
                cases = list(snapshots(attempt, design, kind))
                if not cases:
                    continue
                count += len(cases)
                for policy in POLICIES:
                    row = dict(source=root.name, run=attempt.parent.name, attempt=attempt.name, event=kind,
                               policy=policy, snapshots=len(cases), max_jobs=max(len(a[0]) for a, _ in cases),
                               repeats=repeats)
                    yield {**row, **measure(planner, policy, cases, repeats)}
        if not count:
            raise ValueError(f"No completed Ours or MDD-Base snapshots under {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", default=[SCALE / "runs/resident"])
    parser.add_argument("--library", type=Path, help="Use an existing local library instead of compiling")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, help="Write CSV instead of stdout")
    parser.add_argument("--attempts", type=Path, help="Restrict to accepted runs in demand_attempts.csv")
    args = parser.parse_args()
    allowed = None
    if args.attempts:
        with args.attempts.open(encoding="utf8", newline="") as f:
            allowed = {(r["run"], r["attempt"]) for r in csv.DictReader(f) if r["status"] == "finished"}
    if args.repeats < 1:
        parser.error("repeats must be positive")
    with TemporaryDirectory() as tmp:
        library = args.library or rust_planner.build(Path(tmp))
        with closing(rust_planner.load(library.resolve())) as planner:
            rows = list(benchmark(planner, args.runs, args.repeats, allowed))
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("w", newline="", encoding="utf-8") as out:
            write_csv(out, rows)
    else:
        write_csv(sys.stdout, rows)


def write_csv(out, rows):
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
