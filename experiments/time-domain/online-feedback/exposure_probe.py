"""CPU-only calibration diagnostics for protecting exposed hot pages of returned jobs."""

import sys

from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "read-order"))
import online_check as online  # noqa: E402
from lazy_prefix import page, solve  # noqa: E402
from policies import Decision  # noqa: E402
from endpoint_suffix import front  # noqa: E402

q, e = online.q, online.e


def exposed(jobs, plan):
    return sum(r - plan.keep[i] for i, (_, r, w, _) in enumerate(jobs) if w == 0)


def protect(jobs, capacity, delta, seed, rule):
    """Move a returned job before the first missing suffix, then rebuild the cut."""
    targets = [i for i in seed.order if jobs[i][2] == 0 and jobs[i][1] > seed.keep[i]]
    if not targets:
        return seed
    if rule.startswith("insert"):
        best = seed
        current = exposed(jobs, seed)
        best_key = (seed.cost, current)
        for target in targets:
            order = list(seed.order)
            start = order.index(target)
            order.pop(start)
            for pos in range(start):
                trial = page.fixed(
                    jobs, capacity, order[:pos] + [target] + order[pos:], delta
                )
                lost = exposed(jobs, trial)
                if lost >= current:
                    continue
                if rule == "insert-keep" and trial.K < seed.K:
                    continue
                score = trial.cost
                if rule == "insert-budget":
                    score -= delta * (current - lost)
                if (score, lost) < best_key:
                    best_key = (score, lost)
                    best = trial
        return best
    chosen = max(targets, key=lambda i: jobs[i][1] - seed.keep[i])
    order = list(seed.order)
    order.remove(chosen)
    rank = next((j for j, i in enumerate(order) if jobs[i][0] > jobs[i][1]), len(order))
    order.insert(rank, chosen)
    trial = page.fixed(jobs, capacity, order, delta)
    saved = exposed(jobs, seed) - exposed(jobs, trial)
    if saved <= 0:
        return seed
    if rule in ("both", "strict") and (trial.K < seed.K or trial.cost > seed.cost):
        return seed
    if rule == "strict" and trial.cost == seed.cost:
        return seed
    if rule == "fixed" and trial.cost > seed.cost:
        return seed
    if rule == "budget" and trial.cost > seed.cost + saved * delta:
        return seed
    if rule == "keep" and trial.K < seed.K:
        return seed
    if rule == "immediate":

        def cost(plan):
            return page.replay(jobs, capacity, plan.order, plan.keep, delta)[0]

        if cost(trial) > cost(seed):
            return seed
    return trial


def cases():
    controls = q.references()
    for data in q.selection.SOURCES:
        cal, delta = q.selection.calibration(data)
        for n in q.selection.RULE["n"]:
            for x in q.selection.RULE["capacities"]:
                yield (
                    data,
                    cal[:n],
                    round(e.cpu.calibrated_capacity(cal, n) * x),
                    delta,
                    x,
                    controls[data, n, x, "Ours"],
                )
        if data == "freeinference_xl":
            yield (
                data,
                cal[:40],
                round(e.cpu.calibrated_capacity(cal, 40) * 0.5),
                delta,
                0.5,
                678585500,
            )


def main(rules):
    allowed = {
        "raw",
        "fixed",
        "keep",
        "both",
        "strict",
        "budget",
        "immediate",
        "insert",
        "insert-keep",
        "insert-budget",
    }
    for rule in rules:
        if rule.removeprefix("front-") not in allowed:
            raise ValueError(rule)
    q.selection.verify_lock()
    print("source n x rule opportunities changes saved_us reads plan_ms")
    changes = dict.fromkeys(rules, 0)
    results: dict[str, list[int]] = {rule: [] for rule in rules}
    for data, traces, cap, d, x, baseline in cases():
        for rule in rules:
            changed = opportunities = 0

            def choose(policy, jobs, capacity, step):
                nonlocal changed, opportunities
                jobs = tuple(jobs)
                plan = (front if rule.startswith("front-") else solve)(
                    jobs, capacity, step
                )
                opportunities += exposed(jobs, plan) > 0
                selected = protect(
                    jobs, capacity, step, plan, rule.removeprefix("front-")
                )
                changed += selected is not plan
                return Decision(selected.order, selected.keep, (0,) * len(jobs))

            with patch.object(e.simulator, "decide", choose):
                out = e.simulator.simulate(
                    traces,
                    cap,
                    d,
                    "Ours",
                    batch=16,
                    mode="soft",
                    profile="paired",
                    respect_order=True,
                    refresh_on_return=True,
                )
            assert out["recoveries"] == len(traces) * 6 and out["peak_pages"] <= cap
            saved = baseline - out["J_us"]
            if len(traces) != 40:
                results[rule].append(saved)
                changes[rule] += changed
            if saved or changed or len(traces) == 40:
                print(
                    data,
                    len(traces),
                    x,
                    rule,
                    opportunities,
                    changed,
                    saved,
                    out["read_pages"],
                    round(out["plan_cpu_ms"], 3),
                    flush=True,
                )
    for rule, values in results.items():
        assert len(values) == 18
        print(
            rule,
            sum(values),
            sum(v > 0 for v in values),
            values.count(0),
            sum(v < 0 for v in values),
            min(values),
            "changes",
            changes[rule],
        )


if __name__ == "__main__":
    main(sys.argv[1:] or ("fixed", "front-fixed", "front-both", "raw", "insert"))
