"""Check ALGORITHMS.md coverage. Optionally replay its fresh900 ordered-cost column."""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parent
LAB = EXP / "lab"
CERT = EXP / "time-domain" / "certified"
GUIDE = EXP.parent / "ALGORITHMS.md"
sys.path.insert(0, str(LAB))
import methods  # noqa: E402


def plugins():
    paths = [*LAB.glob("planners/*.py"), *CERT.glob("*.py")]
    registered: dict[str, Path] = {}
    for p in paths:
        if p.name.startswith("_") or not re.search(
            r"^def decide\(", p.read_text(encoding="utf-8"), re.MULTILINE
        ):
            continue
        if p.stem in methods.NAMES:
            raise ValueError(f"Reserved built-in planner name {p.stem}: {p}")
        if p.stem in registered:
            raise ValueError(
                f"Duplicate planner {p.stem}: {registered[p.stem]} and {p}"
            )
        registered[p.stem] = p
    return registered


CUTS = {
    "Batch-Cut": "Ours",
    "Batch-Unlocked": "Ours",
    "Batch-Reserve": "Ours",
    "Batch-Full": "Ours",
    "Cut-Reserve": "Cut-Online",
    "Robust-Cut": "Ours",
    "Robust-Open": "Ours",
    "Robust-Immediate": "Ours",
    "Due-Robust": "Due-Short",
}


def first_safe_cut(name, jobs, capacity, delta, plan, lower):
    """Small independent audit: enumerate at most 16 cuts at the lower corner."""
    if not plan.cost or (name == "Due-Robust" and capacity == max(j[0] for j in jobs)):
        return plan.K
    if name in ("Robust-Cut", "Due-Robust") and plan.K != sum(j[1] for j in jobs):
        return plan.K
    early = tuple((n, r, 0, u) for n, r, _, u in jobs)
    page = methods.page
    args = early, capacity, plan.order
    old = page._at_k(*args, delta, plan.K, plan.L, plan.U)
    for total in range(lower, plan.K):
        new = page._at_k(*args, delta, total, plan.L, plan.U)
        if new is None or any(a > b for a, b in zip(new.starts, old.starts)):
            continue
        if name == "Robust-Immediate":
            original = page.replay(*args, plan.keep, delta)[1]
            actual = page.replay(*args, new.keep, delta)[1]
            if any(a > b for a, b in zip(actual, original)):
                continue
        return total
    return plan.K


def check_retention(name, jobs, capacity, delta, plan, keep):
    """Validate the actual cut, including a noncanonical static optimum."""
    if name == "Release-Vector":
        if (
            len(keep) != len(jobs)
            or any(type(k) is not int or not 0 <= k <= j[1] for j, k in zip(jobs, keep))
            or sum(keep) != plan.K
        ):
            return False
        # Independently demand each slot rank, rather than using by_time limits.
        slots = methods.page._Slots(capacity, delta)
        reads = last = 0
        total = plan.K
        for i in plan.order:
            n, _, w, u = jobs[i]
            reads += n - keep[i]
            last = max(last, w, reads * delta, slots.by_rank(total + reads))
            if last != plan.starts[i]:
                return False
            slots.add(last + u, n)
        return True
    if name not in CUTS:
        return plan.keep == keep
    if len(keep) != len(jobs) or any(type(k) is not int for k in keep):
        return False
    total = sum(keep)
    if plan.L >= plan.U or all(n == r for n, r, _, _ in jobs):
        return plan.keep == keep
    floor = max(plan.L, plan.U - 15)
    if name in ("Batch-Full", "Batch-Reserve", "Cut-Reserve"):
        if (name != "Batch-Full" and not plan.cost) or any(
            k != job[1] for k, job in zip(plan.keep, jobs)
        ):
            return plan.keep == keep
    if name != "Batch-Unlocked":
        hot = 0
        for i in plan.order:
            hot += plan.keep[i]
            if jobs[i][2] == 0 and plan.keep[i]:
                floor = max(floor, hot)
    if name in ("Robust-Cut", "Robust-Open", "Robust-Immediate", "Due-Robust"):
        floor = first_safe_cut(name, jobs, capacity, delta, plan, floor)
    if total != floor:
        return False
    actual = methods.page._at_k(
        jobs, capacity, plan.order, delta, total, plan.L, plan.U
    )
    return (
        actual is not None
        and actual.keep == keep
        and actual.starts == plan.starts
        and actual.cost == plan.cost
    )


def check_read_budget(name, jobs, cap, d, seed, trial):
    if seed.order == trial.order:
        return True
    missing = [n - r for n, r, _, _ in jobs]
    h, g = (next(i for i in p.order if missing[i]) for p in (seed, trial))
    x, y = missing[h], missing[g]
    free = cap - sum(j[1] for j in jobs)
    if not seed.cost or cap <= max(j[0] for j in jobs) or trial.K < seed.K:
        return False
    if name == "Regret-Prefetch":
        budget = (min(16, x - y) - y) * d
        tail = trial.order[trial.order.index(g) + 1 :]
        if (
            jobs[h][2]
            or not jobs[g][2]
            or budget <= 0
            or free + sum(jobs[i][1] - trial.keep[i] for i in tail) < y
        ):
            return False
    else:
        budget = max(0, y - x) * d
        if not jobs[h][2] or jobs[g][2] or y >= 2 * x:
            return False
        if name != "Regret-Read" and (
            y >= x + min(x, 16)
            or (y > x and jobs[h][2] < y * d)
            or x + y > cap - trial.K
            or any(trial.keep[i] != jobs[i][1] for i in (h, g))
        ):
            return False
        if name == "Regret-Commit" and y > min(16, free):
            return False
    old, new = (
        methods.page.replay(jobs, cap, p.order, p.keep, d)[0] for p in (seed, trial)
    )
    if name in ("Clock-Prefix", "Clock-Slack"):
        middle = seed.order[seed.order.index(h) + 1 : seed.order.index(g)]
        if (
            y > x
            or any(missing[i] for i in middle)
            or cap - seed.K < x + y
            or any(
                seed.keep[i] != jobs[i][1]
                for i in seed.order[: seed.order.index(g) + 1]
            )
            or any(trial.starts[i] != seed.starts[i] for i in middle)
        ):
            return False
    if name == "Clock-Slack":
        old_starts, new_starts = (
            methods.page.replay(jobs, cap, p.order, p.keep, d)[1] for p in (seed, trial)
        )
        if (
            jobs[h][2] < (x + y) * d
            or seed.K != trial.K
            or any(a > b for a, b in zip(trial.starts, seed.starts))
            or any(a > b for a, b in zip(new_starts, old_starts))
        ):
            return False
    if name in ("Regret-Clock", "Clock-Prefix", "Clock-Slack"):
        return (
            trial.cost < seed.cost
            and new < old
            and (y <= x or trial.starts[h] <= seed.starts[h])
        )
    return trial.cost <= seed.cost + budget and new <= old + budget


def fresh900(excluded):
    import engine
    from lab import validation

    sys.path.insert(0, str(CERT))
    from relocate import descend, improve

    if validation.digest(validation.INPUT) != validation.FRESH_SHA256:
        raise ValueError("Unexpected fresh900 input")
    planners = {
        k: engine.plugin(p, engine.sha(p)).decide
        for k, p in plugins().items()
        if k not in excluded
    }
    builtins = [
        m for m in methods.NAMES if m not in methods.catalog.BASES and m not in excluded
    ]
    archived = ("SPT", "Greedy-SRPT", "six-rule-adaptation")
    totals: dict[str, tuple[int, int]] = {}
    with validation.INPUT.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 900 or len({r["case"] for r in rows}) != 900:
        raise ValueError("Incomplete fresh900 input")
    for row in rows:
        jobs = tuple(map(tuple, json.loads(row["jobs"])))
        cap, d, opt = (int(row[k]) for k in ("capacity", "delta", "OPT"))
        decisions = {m: methods.decide(m, jobs, cap, d) for m in builtins}
        decisions.update(
            {m: methods.policies.decide(m, jobs, cap, d) for m in archived}
        )
        decisions.update({m: decide(jobs, cap, d) for m, decide in planners.items()})
        plans = {}
        for name, decision in decisions.items():
            plan = methods.page.fixed(jobs, cap, decision.order, d)
            if not check_retention(name, jobs, cap, d, plan, decision.keep):
                raise ValueError(f"Different retention in case {row['case']}, {name}")
            plans[name] = plan
        seed = plans["Ours"]
        for name in (
            "Due-Short",
            "Due-Plain",
            "Due-Exchange",
            "Tie-Release",
            "Tie-Adjacent",
            "Pair-Reserve",
        ):
            if name in plans and (
                plans[name].cost > seed.cost or plans[name].K < seed.K
            ):
                raise ValueError(
                    f"Due-first guard failed in case {row['case']}, {name}"
                )
        regret = (
            "Regret-Read",
            "Regret-Batch",
            "Regret-Commit",
            "Regret-Prefetch",
            "Regret-Clock",
            "Clock-Prefix",
            "Clock-Slack",
        )
        for name in regret:
            if name in plans and not check_read_budget(
                name, jobs, cap, d, seed, plans[name]
            ):
                raise ValueError(f"{name} budget failed in case {row['case']}")
        for name in ("Pair-Reserve", *regret):
            if name in plans and decisions[name].delay != (0,) * len(jobs):
                raise ValueError(f"Unexpected delay in case {row['case']}, {name}")
        for name, parent in {**CUTS, "Release-Vector": "Ours"}.items():
            if name in plans and (
                plans[name].order != plans[parent].order
                or decisions[name].delay != (0,) * len(jobs)
            ):
                raise ValueError(
                    f"Different order or delay in case {row['case']}, {name}"
                )
        plans["improve"] = improve(jobs, cap, d, seed)[0]
        plans["Relocate"] = descend(jobs, cap, d, seed)[0]
        plans["HotBeam-W3 + Relocate"] = descend(jobs, cap, d, plans["HotBeam-W3"])[0]
        if (
            not plans["Relocate"].cost
            <= plans["improve"].cost
            <= plans["Relocate-1"].cost
            <= seed.cost
        ):
            raise ValueError(f"Relocation contract failed in case {row['case']}")
        for name, plan in plans.items():
            if plan.cost < opt:
                raise ValueError(
                    f"Below reference optimum in case {row['case']}, {name}"
                )
            hits, cost = totals.get(name, (0, 0))
            totals[name] = hits + (plan.cost == opt), cost + plan.cost
    return {name: f"{hits} / {cost}" for name, (hits, cost) in totals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fresh", action="store_true", help="recompute ordered costs on fresh900"
    )
    args = parser.parse_args()
    guide = GUIDE.read_text(encoding="utf-8")
    rows = re.findall(r"^\| `([^`]+)` \| (.+)\|$", guide, re.MULTILINE)
    documented = {name for name, _ in rows}
    missing = (set(methods.NAMES) | set(plugins())) - documented
    if missing:
        raise SystemExit(f"Missing algorithm rows in {GUIDE.name}: {sorted(missing)}")
    for link in re.findall(r"\]\(([^)]+)\)", guide):
        if link.startswith("#") and f'id="{link[1:]}"' not in guide:
            raise SystemExit(f"Broken section link: {link}")
        if "://" not in link and not (GUIDE.parent / link.split("#")[0]).exists():
            raise SystemExit(f"Broken link: {link}")
    print(
        f"Covered {len(methods.NAMES)} built-ins, {len(plugins())} plugins. Local paths OK."
    )
    if args.fresh:
        excluded = {
            n for n, r in rows if r.split("|")[-1].strip() in ("未测", "不适用")
        }
        excluded &= set(methods.NAMES) | set(plugins())
        if excluded:
            print(f"Outside fresh900 comparison: {sorted(excluded)}")
        results = fresh900(excluded)
        mismatches = [
            f"{name}: expected {value}"
            for name, value in results.items()
            if not any(n == name and r.split("|")[-1].strip() == value for n, r in rows)
        ]
        if mismatches:
            raise SystemExit("\n".join(mismatches))
        print(f"fresh900: verified {len(results)} rows of hits and total ordered cost.")


if __name__ == "__main__":
    main()
