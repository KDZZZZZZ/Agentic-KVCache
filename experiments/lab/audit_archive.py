"""Read-only consistency audit of saved scores. No planner or simulator imports."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from math import ceil, isclose
from pathlib import Path
from statistics import median

LAB = Path(__file__).resolve().parent
EXP = LAB.parent
OLD = EXP / "kv-replay/kv_experiments"
A = OLD / "results"
REF = EXP / "redesign/cpu/results/refresh"
S, R = REF / "synthetic", REF / "regression"
PAPER = set("A EDD SPT MDD Nalar Continuum CacheWise RR-Evict TokenCake TripleKV-Oracle MIA-style D E".split())
HASHES: dict[str, str] = {}


def digest(path):
    key = path.relative_to(EXP).as_posix()
    if key not in HASHES:
        HASHES[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    return HASHES[key]


def load(path):
    digest(path)
    with path.open(encoding="utf-8-sig") as src:
        return list(csv.DictReader(src)) if path.suffix == ".csv" else json.load(src)


def check(ok, label):
    if not ok:
        raise ValueError(f"Inconsistent saved results: {label}")


def fields(row, keys):
    return tuple(row[k] for k in keys.split())


def index(rows, keys, n):
    entries = {fields(row, keys): row for row in rows}
    check(len(entries) == len(rows) == n, (keys, n, len(entries), len(rows)))
    return entries


def comparison(cells):
    deltas = [r["E"] - r["MDD"] for r in cells.values()]
    return dict(
        cells=len(cells),
        E_vs_MDD=signs(deltas),
        sum_J_us={p: sum(r[p] for r in cells.values()) for p in sorted(PAPER)},
    )


def signs(deltas):
    return [sum(d < 0 for d in deltas), deltas.count(0), sum(d > 0 for d in deltas)]


def paper(rows, keys, count, policies=PAPER):
    cells: dict[tuple, dict[str, int]] = defaultdict(dict)
    for r in rows:
        cell = cells[fields(r, keys)]
        cell[r["policy"]] = int(r["J_us"])
        n = int(r["concurrency"]) * (1 if r.get("stage") == "snapshot" else 6)
        check(int(r["recoveries"]) == n and int(r["J_us"]) >= 0, r)
        if "mean_us" in r:
            check(
                isclose(float(r["mean_us"]) * n, int(r["J_us"]))
                and int(r["peak_pages"]) <= int(r.get("capacity", r.get("capacity_blocks"))),
                r,
            )
    check(
        len(rows) == count * len(policies)
        and len(cells) == count
        and all(v.keys() == policies for v in cells.values()),
        keys,
    )
    return cells


def workloads():
    sessions = load(A / "freeinference_sessions.csv")
    index(sessions, "pack sid turn", 288)
    check(
        len({r["sid"] for r in sessions}) == 48 and set(Counter(r["sid"] for r in sessions).values()) == {6},
        "sessions",
    )
    fi = "pack concurrency pressure capacity_blocks block_us"
    raw = load(A / "freeinference.csv")
    check(all(r["status"] == "complete" for r in raw), "FreeInference raw")
    paper(raw, fi, 27, set("ABDE"))
    free = paper(load(A / "freeinference_paper.csv"), fi, 27)
    lm = "pack concurrency capacity page_us turn"
    results = {"FreeInference_batch16": comparison(free)}
    snapshots = {}
    for prefix, batch, count in [("paper_test", 16, 108), ("paper_page_test", 1, 9)]:
        rows = [r for i in (1, 2, 3) for r in load(A / f"{prefix}{i}.csv")]
        check(
            all(int(r["batch"]) == batch and (r["stage"] == "closed") == (r["turn"] == "-1") for r in rows), prefix
        )
        for stage, n in (("closed", count), ("snapshot", count * 6)):
            cells = paper([r for r in rows if r["stage"] == stage], lm, n)
            results[f"LMCache_{stage}_batch{batch}"] = comparison(cells)
            if batch != 16:
                continue
            if stage == "snapshot":
                snapshots = cells
            else:
                pairs = index(load(A / "paper_paired.csv"), "other", 12)
                for p in PAPER - {"E"}:
                    row = pairs[p,]
                    d = [v["E"] - v[p] for v in cells.values()]
                    check(signs(d) == list(map(int, fields(row, "ours_lower equal ours_higher"))), row)
                    check(
                        all(
                            isclose(t / 1000, float(row[k + "_delta_ms"]))
                            for k, t in (("median", median(d)), ("min", min(d)), ("max", max(d)))
                        ),
                        row,
                    )
    e2 = load(A / "e2.csv")
    index(e2, "stage pack concurrency tier bw_x snapshot_turn u_factor policy batch retention", 8136)
    check(all(int(r["J_us"]) >= int(r["lower_us"] or 0) for r in e2), "e2 bound")
    results["legacy_e2_rows"] = dict(Counter("/".join(fields(r, "stage retention batch u_factor")) for r in e2))
    index(load(A / "paper_tuned_test.csv"), "pack concurrency tier bw policy", 432)
    index(load(A / "shared.csv"), "pack turn tier policy layout", 216)
    return results, snapshots


def rerun():
    saved = load(A / "archive_rerun.json")
    check(digest(OLD / "old.json") == saved["sha256"]["input"], "rerun input")
    counts = dict(tiny=200, suite=108, scaling=50, stress=160, mixed=80)
    for name, n in counts.items():
        group = saved["groups"][name]
        rows, summary = group["records"], group["summary"]
        index(rows, "id", n)
        check(n == summary["count"], name)
        for col, total in summary["totals"].items():
            check(sum(Fraction(r[col]) for r in rows) == Fraction(total), (name, col))
        check(
            all(
                Fraction(r["lower"])
                <= Fraction(r.get("optimum", r["new"]))
                <= Fraction(r["new"])
                <= Fraction(r["ordered"])
                for r in rows
            ),
            name,
        )
        for col in ("event", "portfolio"):
            changes = [Fraction(r["new"]) - Fraction(r[col]) for r in rows]
            check(signs(changes) == summary["vs_" + col]["better_tie_worse"], name)
    return counts


def fixed():
    cases = index(load(A / "e1.csv"), "case", 1000)
    keep = index(load(A / "retention_ablation.csv"), "case", 1000)
    eager = index(load(A / "eager_windows.csv"), "case", 1000)
    for key, r in cases.items():
        a, w = keep[key], eager[key]
        opt, cost, d, m = map(int, fields(r, "optimal_ms free_ms page_ms capacity"))
        check(
            0 <= int(r["lower_ms"]) <= opt <= min(cost, int(r["fixed_ms"]), int(r["edd_ms"]))
            and cost - opt == int(r["extra_ms"])
            and (not r["rel_gap"] if not opt else isclose(float(r["rel_gap"]), cost / opt - 1)),
            r,
        )
        check(
            fields(r, "L U K fixed_ms") == fields(a, "L U selected exact_ms")
            and int(a["one_candidate_ms"]) >= int(a["exact_ms"]),
            a,
        )
        check((opt == 0) == (r["min_capacity"] != "infeasible" and int(r["min_capacity"]) <= m), r)
        check(
            (w["feasible"] == "True")
            == (bool(w["min_pages"]) and int(w["min_pages"]) <= m)
            == (w["max_page_ms"] != "None" and Fraction(w["max_page_ms"]) >= d),
            w,
        )
    tiny = index(load(A / "paper_tiny.csv"), "case policy", 13000)
    for (i, p), r in tiny.items():
        base = cases[i,]
        check(
            p in PAPER
            and r["static_opt_ms"] == base["optimal_ms"]
            and float(r["stall_ms"]) - int(r["static_opt_ms"]) == float(r["delta_ms"]) >= 0
            and (p != "E" or float(r["stall_ms"]) == int(base["free_ms"])),
            r,
        )
    gaps = [int(r["extra_ms"]) for r in cases.values()]
    out = dict(
        cases=len(cases),
        hits=gaps.count(0),
        zero=sum(r["optimal_ms"] == "0" for r in cases.values()),
        mean_extra_ms=sum(gaps) / len(gaps),
        max_extra_ms=max(gaps),
    )
    check(out == load(A / "run_audit.json")["exact"], out)
    out["one_candidate_worse"] = [k[0] for k, r in keep.items() if r["exact_ms"] != r["one_candidate_ms"]]
    return out


def frontiers():
    dense = index(load(A / "frontier_dense.csv"), "capacity bw_x", 1728)
    for axis, size in [(0, 36), (1, 48)]:
        groups = defaultdict(list)
        for key, r in dense.items():
            j = int(r["edd_ordered_us"])
            check((r["zero"] == "1") == (j == 0), r)
            groups[key[1 - axis]].append((float(key[axis]), j))
        for group in groups.values():
            costs = [j for _, j in sorted(group)]
            check(len(costs) == size and costs == sorted(costs, reverse=True), "dense frontier")
    real = index(load(A / "real_frontiers.csv"), "pack turn", 18)
    for r in real.values():
        m, b = r["min_capacity"], r["max_page_us"]
        check(fields(r, "M_minus M_at M_plus") == (("illegal_initial", "1", "1") if m else ("none",) * 3), r)
        check(fields(r, "B_slower B_at B_faster") == (("",) * 3 if b in ("None", "inf") else ("0", "1", "1")), r)
    return dict(dense=len(dense), zero=sum(r["zero"] == "1" for r in dense.values()), real=len(real))


def synthetic():
    keys = "seed template deadline regime memory"
    runs = index(load(S / "runs.csv"), keys + " policy", 1152)
    pairs = index(load(S / "pairs.csv"), keys + " control", 864)
    meta = load(S / "manifest.json")
    check(len(runs) == 4 * meta["cells"] == 48 * meta["templates"], meta)
    groups = defaultdict(list)
    for key, r in runs.items():
        own = runs[(*key[:-1], "Ours")]
        cost, opt = int(r["J"]), int(r["OPT"])
        check(cost - opt == int(r["gap_to_OPT"]) >= 0 and (r["zero_certificate"] == "True") == (opt == 0), r)
        check(
            sorted(json.loads(r["order"])) == list(range(4))
            and all(0 <= k <= j[1] for k, j in zip(json.loads(r["keep"]), json.loads(r["jobs"]), strict=True)),
            r,
        )
        diff = int(own["J"]) - cost
        if key[-1] != "Ours":
            pair = pairs[key]
            check(
                fields(pair, "jobs OPT capacity delta")
                == fields(own, "jobs OPT capacity delta")
                == fields(r, "jobs OPT capacity delta")
                and fields(pair, "ours_J control_J delta_J") == (own["J"], r["J"], str(diff)),
                pair,
            )
        for axis in ("all", "deadline", "regime", "memory", "factorial"):
            label = "/".join(key[2:5]) if axis == "factorial" else r.get(axis, "all")
            groups[axis, label, key[-1]].append((cost, opt, diff, float(r["plan_median_us"])))
    stored = index(load(S / "summary.csv"), "axis stratum policy", 80)
    check(stored.keys() == groups.keys(), "synthetic strata")
    for k, group in groups.items():
        row = stored[k]
        costs, opts, diffs, times = zip(*group)
        gaps = [c - o for c, o in zip(costs, opts)]
        actual = [len(group), gaps.count(0), sum(costs), sum(opts), max(gaps)]
        check(
            actual
            == list(map(int, fields(row, "conditions opt_hits sum_J_ticks sum_OPT_ticks max_additive_gap_ticks"))),
            row,
        )
        check(
            k[-1] == "Ours" or signs(diffs) == list(map(int, fields(row, "ours_wins ours_ties ours_losses"))), row
        )
        check(
            median(times) == float(row["plan_median_us"])
            and sorted(times)[ceil(0.95 * len(times)) - 1] == float(row["plan_p95_us"]),
            row,
        )
    return {k[-1]: r for k, r in stored.items() if k[0] == "all"}


def regression(snapshots):
    zero = load(R / "zero_snapshots.csv")
    keys = "pack concurrency capacity_pages page_us turn"
    index(zero, keys, 136)
    stats = load(R / "zero_summary.json")
    check(stats["scanned"] == len(snapshots) and stats["certified_zero_with_missing"] == len(zero), stats)
    for p in ("ideal", "engine", "archive"):
        check(stats[p + "_zero"] == sum(r[p + "_J_us"] == "0" for r in zero), stats)
    batches = index(load(R / "batches.csv"), "case order refresh batch fit_prefetch", 1088)
    meta = load(R / "batch_manifest.json")
    variants = [(str(o), str(f), "16", "False") for o, f in product((False, True), repeat=2)]
    variants += [("True", "True", b, str(b == "16")) for b in ("16", "8", "4", "1")]
    for i, r in enumerate(zero):
        check(snapshots[fields(r, keys)]["E"] == int(r["archive_J_us"]), r)
        for v in variants:
            b = batches[str(i), *v]
            check(fields(b, keys) == fields(r, keys) and (b["J_us"] == "0") == (b["first_late_id"] == ""), b)
        check(
            fields(batches[str(i), *variants[3]], "J_us read_pages refusals")
            == fields(r, "engine_J_us engine_reads engine_refusals"),
            r,
        )
    for i in (0, 1):
        events = load(R / f"case99_fit_{i}.json")
        b = batches["99", *variants[3 + i]]
        check(
            sum(x["at"] - x["due"] for x in events if x["event"] == "resume") == int(b["J_us"])
            and sum(x["pages"] for x in events if x["event"] == "read_complete") == int(b["read_pages"]),
            b,
        )
    dims = "dataset pack concurrency capacity_multiple capacity_pages speed_multiple page_us"
    baseline = index(
        [
            r
            for p in ("lmcache", "freeinference", "tracelab")
            for r in load(REF / p / "runs.csv")
            if r["policy"] == "Ours"
        ],
        dims,
        122,
    )
    fit = index(load(R / "closed_loop_fit.csv"), dims, 122)
    check(meta["snapshots"] == len(batches) and meta["closed_loop"] == len(fit), meta)
    for k, r in fit.items():
        check(
            all(
                int(r[d]) - int(baseline[k][d]) == int(r["delta_" + d])
                for d in "J_us max_us p95_us read_pages replans capacity_refusals".split()
            ),
            r,
        )
    return dict(
        **stats,
        batches=len(batches),
        fit_vs_native=signs([int(r["delta_J_us"]) for r in fit.values()]),
        batch_source_drift=[
            name
            for name, path in (
                ("driver", REF.parent.parent / "refresh_capacity.py"),
                ("simulator", OLD / "simulator.py"),
                ("solver", EXP / "prefix-study/prefix_solver.py"),
            )
            if digest(path) != meta[name + "_sha256"]
        ],
    )


def main():
    hashes = OLD / "SHA256SUMS"
    digest(hashes)
    drift = []
    for line in hashes.read_text(encoding="utf8").splitlines():
        expected, name = line.split("  ", 1)
        if digest(OLD / name) != expected:
            check(name.endswith(".py"), name)
            drift.append(name)
    results, snapshots = workloads()
    report = dict(
        scope="Saved table integrity and arithmetic only. No replay or independent optimization.",
        sign_order=["lower", "equal", "higher"],
        archive_rerun=rerun(),
        archive_code_drift=drift,
        workloads=results,
        fixed=fixed(),
        frontiers=frontiers(),
        synthetic=synthetic(),
        regression=regression(snapshots),
        sha256=HASHES,
    )
    path = LAB / "audit/archive.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf8")
    print(f"{len(HASHES)} input hashes. Archive code changes: {drift}. Regression: {report['regression']}")


if __name__ == "__main__":
    main()
