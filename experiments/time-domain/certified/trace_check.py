"""Equal expansion budgets on independently warmed turns 1 and 6 of 122 CPU cells.

Uses the three previously evaluated datasets and the revised CPU grid pinned by
lab/frozen.json. No closed-loop replay, future use times or new holdouts.
"""

import csv
import json
import sys
from pathlib import Path
from time import perf_counter_ns

from certified_solver import optimize, page, solve_with_prefixes
import replay_trials as rt
from relocate import descend
from timetable import feasible_retention, waiting_area

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "refinement"))
from search import solve as heuristic  # noqa: E402

OUT = HERE / "results"
LIMIT = 32
METHODS = ("plain", "conditioned", "integrated")


def snapshots():
    lock = json.loads(
        (HERE.parents[1] / "lab" / "frozen.json").read_text(encoding="utf8")
    )
    for source, count in rt.DATASETS.items():
        data = rt.CPU.parent / "data" / (source + ".json.gz")
        runs = rt.CPU / "results" / "refresh" / source / "runs.csv"
        for path in (data, runs):
            assert rt.digest(path) == lock[path.relative_to(HERE.parents[2]).as_posix()]
        doc, packs = rt.cpu.load_dataset(data)
        cells = set()
        with runs.open(encoding="utf8", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["policy"] != "Ours":
                    continue
                pack, n = row["pack"], int(row["concurrency"])
                cap, delta = int(row["capacity_pages"]), int(row["page_us"])
                mult, speed = (
                    float(row["capacity_multiple"]),
                    float(row["speed_multiple"]),
                )
                key = rt.cpu.cell_key(pack, n, mult, speed)
                assert key not in cells and pack != "cal" and len(packs[pack]) >= n
                assert cap == max(
                    1, round(rt.cpu.calibrated_capacity(packs["cal"], n) * mult)
                )
                assert delta == max(1, round(doc["baseline_page_us"] / speed))
                cells.add(key)
                for turn in (1, 6):
                    # Match lab/engine.py's ordered independent-snapshot path.
                    states = [s[turn - 1] for s in packs[pack][:n]]
                    hot = rt.simulator.warm([s.pages for s in states], cap)
                    jobs = tuple(
                        (s.pages, r, s.gap, s.estimate) for s, r in zip(states, hot)
                    )
                    yield doc["dataset"], key, turn, jobs, cap, delta
        assert len(cells) == count


def evaluate(index, dataset, cell, turn, jobs, cap, delta):
    start = perf_counter_ns()
    seed = solve_with_prefixes(jobs, cap, delta)
    seed_ns = perf_counter_ns() - start
    reference = rt.cpu.decide("Ours", jobs, cap, delta)
    assert (reference.order, reference.keep) == (seed.order, seed.keep)
    row = dict(
        dataset=dataset,
        cell=cell,
        turn=turn,
        n=len(jobs),
        capacity_pages=cap,
        page_us=delta,
        max_expansions=LIMIT,
        ours_us=seed.cost,
        zero=int(seed.cost == 0),
        ours_ns=seed_ns,
        ours_order=json.dumps(seed.order),
    )
    start = perf_counter_ns()
    moved, passes, trials = descend(jobs, cap, delta, seed)
    row["move_ns"] = perf_counter_ns() - start
    row.update(
        move_us=moved.cost,
        passes=passes,
        trials=trials,
        neighbors=passes * (len(jobs) - 1) ** 2,
        move_order=json.dumps(moved.order),
    )
    start = perf_counter_ns()
    hot = heuristic("HotBeam-W3", jobs, cap, delta)
    row["hot_ns"] = perf_counter_ns() - start
    row.update(hot_us=hot.cost, hot_order=json.dumps(hot.order))
    for method in METHODS if index % 2 == 0 else reversed(METHODS):
        start = perf_counter_ns()
        result = optimize(
            jobs,
            cap,
            delta,
            order=seed.order,
            conditioned=method != "plain",
            refine=method == "integrated",
            max_expansions=LIMIT,
        )
        elapsed = perf_counter_ns() - start
        p = result.plan
        assert result.expanded <= LIMIT and 0 <= result.lower <= p.cost <= seed.cost
        assert p == page.fixed(jobs, cap, p.order, delta)
        assert p.K in feasible_retention(jobs, cap, p.starts, delta)
        assert waiting_area(jobs, p.starts) == p.cost
        row.update(
            {
                f"{method}_us": p.cost,
                f"{method}_lower_us": result.lower,
                f"{method}_optimal": int(result.optimal),
                f"{method}_expanded": result.expanded,
                f"{method}_ns": elapsed,
                f"{method}_order": json.dumps(p.order),
            }
        )
    assert row["integrated_us"] <= moved.cost <= seed.cost
    assert max(row[m + "_lower_us"] for m in METHODS) <= min(
        row[m + "_us"] for m in (*METHODS, "hot", "move")
    )
    return row


def summarize(rows):
    groups = list(dict.fromkeys((r["dataset"], r["n"]) for r in rows))
    groups.extend((ds, 0) for ds in dict.fromkeys(r["dataset"] for r in rows))
    groups.append(("all", 0))
    for ds, n in groups:
        group = [r for r in rows if ds in ("all", r["dataset"]) and n in (0, r["n"])]
        for method in METHODS:
            yield dict(
                dataset=ds,
                n=n or "all",
                cases=len(group),
                zero=sum(r["zero"] for r in group),
                method=method,
                max_expansions=LIMIT,
                ours_us=sum(r["ours_us"] for r in group),
                hot_us=sum(r["hot_us"] for r in group),
                move_us=sum(r["move_us"] for r in group),
                move_trials=sum(r["trials"] for r in group),
                move_neighbors=sum(r["neighbors"] for r in group),
                move_ms=sum(r["move_ns"] for r in group) / 1e6,
                hot_ms=sum(r["hot_ns"] for r in group) / 1e6,
                sum_us=sum(r[method + "_us"] for r in group),
                sum_lower_us=sum(r[method + "_lower_us"] for r in group),
                optimal=sum(r[method + "_optimal"] for r in group),
                improved=sum(r[method + "_us"] < r["ours_us"] for r in group),
                expanded=sum(r[method + "_expanded"] for r in group),
                seed_ms=sum(r["ours_ns"] for r in group) / 1e6,
                search_ms=sum(r[method + "_ns"] for r in group) / 1e6,
            )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    rows = [evaluate(i, *snapshot) for i, snapshot in enumerate(snapshots())]
    assert len(rows) == 244
    OUT.mkdir(exist_ok=True)
    rt.cpu.write_csv(OUT / "trace_snapshots.csv", rows)
    rt.cpu.write_csv(OUT / "trace_summary.csv", list(summarize(rows)))
    print(f"Verified {len(rows)} independently warmed snapshots with all search modes.")
