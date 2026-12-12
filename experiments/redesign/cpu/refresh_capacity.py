"""Separate prefetch batch granularity from priority and stale-plan effects."""
import csv
import json
import os
from pathlib import Path

from refresh_eval import OUT, HERE, SOURCES, cpu, digest, simulator, prefix_solver
import regression


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def snapshots():
    old = read(HERE / "results/regression/zero_snapshots.csv")
    new = read(OUT / "regression/zero_snapshots.csv")
    assert len(old) == len(new) == 136
    folder = Path.cwd()
    try:
        os.chdir(cpu.ARCHIVE)
        packs = regression.load()
    finally:
        os.chdir(folder)
    _, estimates = regression.calibrate(packs["cal"])
    rows = []
    conditions = [(False, False, 16), (False, True, 16), (True, False, 16),
                  (True, True, 16), (True, True, 8), (True, True, 4), (True, True, 1)]
    for index, (base, revised) in enumerate(zip(old, new)):
        meta = {k: base[k] for k in ("pack", "concurrency", "capacity_pages", "page_us", "turn")}
        assert all(revised[k] == v for k, v in meta.items())
        cap, delta = int(base["capacity_pages"]), int(base["page_us"])
        seq = regression.shape(packs[base["pack"]][:int(base["concurrency"])], estimates)
        traces, jobs, hot = regression.one_snapshot(seq, int(base["turn"]), cap)
        assert prefix_solver.solve_with_prefixes(jobs, cap, delta).cost == 0
        for order, refresh, batch in conditions:
            for fit in ((False, True) if order and refresh and batch == 16 else (False,)):
                result = simulator.simulate(
                    traces, cap, delta, "Ours", batch=batch, initial=hot, profile="paired", mode="soft",
                    refresh_on_return=refresh, respect_order=order, fit_prefetch=fit, actions=True)
                if not order and not refresh:
                    assert result["J_us"] == int(base["engine_J_us"])
                if order and refresh and batch == 16 and not fit:
                    assert result["J_us"] == int(revised["engine_J_us"])
                first = next((e for e in result["events"]
                              if e["event"] == "resume" and e["at"] > e["due"]), {})
                rows.append(dict(case=index, **meta, order=order, refresh=refresh, batch=batch,
                                 fit_prefetch=fit, J_us=result["J_us"], read_pages=result["read_pages"],
                                 refusals=result["capacity_refusals"], first_late_id=first.get("i"),
                                 due_us=first.get("due"), resume_us=first.get("at")))
                if index == 99 and order and refresh and batch == 16:
                    cpu.write_json(OUT / f"regression/case99_fit_{int(fit)}.json", result["events"])
    cpu.write_csv(OUT / "regression/batches.csv", rows)
    return len(rows)


def closed_loop():
    rows = []
    for name in SOURCES:
        folder = OUT / name
        manifest = json.loads((folder / "manifest.json").read_text())
        source = HERE.parent / "data" / (name + ".json.gz")
        assert digest(source) == manifest["dataset_sha256"]
        for module in (simulator, prefix_solver):
            assert digest(module.__file__) == manifest["source_sha256"][Path(module.__file__).name]
        _, packs = cpu.load_dataset(source)
        for f in sorted((folder / "cells").glob("*.json")):
            cell = json.loads(f.read_text())
            meta, base = cell["case"], cell["runs"]["Ours"]
            seq = packs[meta["pack"]][:meta["concurrency"]]
            result = simulator.simulate(seq, meta["capacity_pages"], meta["page_us"], "Ours",
                                        batch=16, profile="paired", mode="soft", fit_prefetch=True)
            assert result["peak_pages"] <= meta["capacity_pages"]
            row = dict(meta)
            for k in ("J_us", "max_us", "p95_us", "read_pages", "replans", "capacity_refusals"):
                row[k] = result[k]
                row["delta_" + k] = result[k]-base[k]
            rows.append(row)
    assert len(rows) == 122
    cpu.write_csv(OUT / "regression/closed_loop_fit.csv", rows)
    return len(rows)


if __name__ == "__main__":
    cpu.write_json(OUT / "regression/batch_manifest.json", dict(
        snapshots=snapshots(), closed_loop=closed_loop(), driver_sha256=digest(__file__),
        simulator_sha256=digest(simulator.__file__), solver_sha256=digest(prefix_solver.__file__),
        interpretation="Post-hoc. fit_prefetch is opt-in, all change columns are fit minus default."))
