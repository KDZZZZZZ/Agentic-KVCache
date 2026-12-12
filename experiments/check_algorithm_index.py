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
            raise ValueError(f"Duplicate planner {p.stem}: {registered[p.stem]} and {p}")
        registered[p.stem] = p
    return registered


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
            if plan.keep != decision.keep:
                raise ValueError(f"Different retention in case {row['case']}, {name}")
            plans[name] = plan
        seed = plans["Ours"]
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
