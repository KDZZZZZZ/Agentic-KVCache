"""Cross-check saved evidence only. No planner, simulator or benchmark imports."""

import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
THEORY = EXP / "redesign/theory/results"
PREFIX = EXP / "prefix-study"
TD = EXP / "time-domain"
ARCHIVE = EXP / "kv-replay/kv_experiments"
CPU = EXP / "redesign/cpu"
OUTPUT = HERE / "audit/theory.json"
HASHES: dict[str, str] = {}


def check(condition, context):
    if not condition:
        raise ValueError(f"Archived evidence inconsistent: {context}")


def digest(path):
    value = hashlib.sha256(path.read_bytes()).hexdigest()
    HASHES[path.relative_to(EXP).as_posix()] = value
    return value


def read(path):
    digest(path)
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf8"))
    handle = (
        gzip.open(path, "rt", encoding="utf8", newline="")
        if path.suffix == ".gz"
        else path.open(encoding="utf8", newline="")
    )
    with handle as stream:
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in stream]
        return list(csv.DictReader(stream))


def theory():
    grid = read(THEORY / "t1_grid.json")
    path = THEORY / grid["rows_file"]
    check(digest(path) == grid["sha256"], path)
    rows = read(path)
    check(len(rows) == len({(r["M"], r["i"], r["j"], r["k"]) for r in rows}) == 86016, "grid keys")
    counts = dict(
        cases=len(rows),
        fixed_oracle_match=sum(r["fixed"] == r["oracle"] for r in rows),
        zero_inputs=sum(r["free"] == "0" for r in rows),
        partial_wins=sum(int(r["fixed"]) < int(r["whole"]) for r in rows),
        crossed=sum(int(r["L"]) > int(r["U"]) for r in rows),
    )
    for metric in ("fixed", "whole", "free"):
        counts["sum_" + metric] = sum(int(r[metric]) for r in rows)
    check(
        all(grid["total"][k] == grid["manuscript_counts"][k] == v for k, v in counts.items()), "grid totals"
    )

    cp = read(THEORY / "t1_cp.json")
    queries = read(THEORY / "t1_cp_queries.jsonl")
    statuses = Counter(r["status"] for r in queries)
    check(statuses == cp["statuses"] == {"OPTIMAL": 650, "INFEASIBLE": 9}, "CP status")
    check({r["case"] for r in queries} == set(cp["inputs"]), "CP inputs")
    matched = 0
    for r in queries:
        expected = r.get("expected")
        if expected == "infeasible":
            check(r["status"] == "INFEASIBLE", r["case"])
        elif expected is not None:
            check(Fraction(expected) * r["scale"] == r["objective_ticks"], r["case"])
            matched += 1
    check(matched == cp["matched_expected_objective"] == 646, "CP optima")
    random = read(THEORY / "t1_random5000.json")
    check(
        random["instances"]
        == random["random_fixed_orders_matching_oracle"]
        == random["valid_global_bounds"]
        == 5000,
        "random",
    )
    scale = read(THEORY / "t2_scaling.jsonl")
    settings = read(THEORY / "t2_scaling.json")

    def key(r):
        return r["panel"], r["n"], r["pages"]

    check(
        Counter((key(r), r["seed"]) for r in scale)
        == Counter((key(r), s) for r in settings["rows"] for s in settings["seeds"]),
        "scaling coverage",
    )
    for r in scale:
        v = r["objectives_or_checksums"]
        for a, b in (
            ("all_keep_vectors", "endpoints"),
            ("all_K", "endpoints"),
            ("fresh_round_FT", "batch_round_FT"),
            ("fresh_path_FT", "batch_path_FT"),
        ):
            if a in v:
                check(v[a] == v[b], (key(r), a))
    return dict(
        grid=counts,
        cp_inputs=len(cp["inputs"]),
        cp_status=statuses,
        cp_expected_matched=matched,
        random_cases=random["instances"],
        scaling_rows=len(scale),
        settings=len(settings["rows"]),
        path_checks=sum(r["all_child_path_values_compared"] or 0 for r in scale),
        midpoint_checks=sum(r["middle_candidate_values_compared"] for r in scale),
    )


def prefix():
    tree = read(PREFIX / "oracle_results.json")
    workloads = read(PREFIX / "workload_results.json")
    check(tree == read(THEORY / "t1_prefix_tree.json"), "duplicate tree reports")
    check(workloads == read(THEORY / "t1_incremental_workloads.json"), "duplicate workload reports")
    sizes = tree["full_tree_counts"]
    roots = sum(tree["all_prefix_case_counts"].values())
    suffix = read(THEORY / "t1_suffix.json")["counts"]
    check(
        roots + sizes["extensions"]
        == suffix["prefixes"]
        == suffix["individual_valid"]
        == suffix["rank_valid"]
        == suffix["nonterminal_bellman_matches"] + suffix["empty_suffix"],
        "prefix totals",
    )
    groups = [workloads[k] for k in ("archived_small", "new_seeded_small", "lmcache")]
    policies = read(PREFIX / "policy_results.json")
    for s in ("random", "boundary"):
        group = policies[s]
        for k in ("ordered_J_all_cases", "asap_J_all_cases"):
            check(
                sum(group[k].values()) == group["cases"] == group["slow_orders_matched_against_incremental"],
                s,
            )
    return dict(
        trees=roots,
        extensions=sizes["extensions"],
        fixed_K=sizes["fixed_total_track_checks"],
        suffix_prefixes=suffix["prefixes"],
        workload_snapshots=sum(r["snapshots"] for r in groups),
        workload_extensions=sum(r["extensions"] for r in groups),
        raw_order_tests={
            s: dict(cases=policies[s]["cases"], changed=policies[s]["different_path"])
            for s in ("random", "boundary")
        },
    )


def provenance(folder, snapshot):
    replay = read(folder / "replay_manifest.json")
    expected = {EXP / k: v for k, v in snapshot["sha256"].items()}
    expected.update({TD / k: v for k, v in replay["source_sha256"].items()})
    for dataset, info in replay["frozen"].items():
        expected[CPU.parent / "data" / (dataset + ".json.gz")] = info["input_sha256"]
        expected[CPU / "results" / dataset / "runs.csv"] = info["runs_sha256"]
    for name, value in replay["frozen_source_sha256"].items():
        path = next(p / name for p in (CPU, PREFIX, ARCHIVE) if (p / name).is_file())
        if path in expected:
            check(value == expected[path], name)
        expected[path] = value
    drift = {}
    for path, value in expected.items():
        if digest(path) != value:
            frozen = EXP / "frozen-v1" / path.name
            drift[path.relative_to(EXP).as_posix()] = dict(
                expected=value,
                current=digest(path),
                frozen_v1_matches=frozen.exists() and digest(frozen) == value,
            )
    cells = read(folder / "replay_cells.csv")
    per_method = Counter(r["method"] for r in cells)
    check(per_method == {m: replay["cells"] for m in replay["methods"]}, "replay method coverage")
    check(len({(r["dataset"], r["cell"], r["method"]) for r in cells}) == len(cells), "replay keys")
    return dict(files_checked=len(expected), drift=drift, archived_replay_rows=len(cells))


def snapshots():
    first = TD / "results"
    second = TD / "refinement/results"
    inputs = read(first / "instances.csv") + read(second / "fresh.csv")
    unique, opt, details = set(), {}, {}
    for r in inputs:
        dataset = r.get("dataset", "fresh900")
        unique.add((tuple(sorted(map(tuple, json.loads(r["jobs"])))), r["capacity"], r["delta"]))
        opt[dataset, r["case"]] = int(r["OPT"])
    check(len(unique) == len(opt) == len(inputs) == 2368, "snapshot identity")
    seen: dict[tuple, tuple] = {}
    reports = {}
    for folder in (first, second):
        manifest = read(folder / "snapshot_manifest.json")
        rows = read(folder / "plans.csv")
        check(len(rows) == manifest["plans"], folder)
        groups: dict[tuple, dict] = defaultdict(dict)
        overlap = 0
        for r in rows:
            d, i, method = r["dataset"], r["case"], r["method"]
            check(opt[d, i] == int(r["OPT"]) <= int(r["immediate_J"]) <= int(r["ordered_J"]), (d, i, method))
            check(i not in groups[d, method], "duplicate plan")
            groups[d, method][i] = r
            key = d, i, method
            plan = tuple(r[k] for k in ("order", "keep", "ordered_J", "immediate_J"))
            if key in seen:
                overlap += 1
                check(seen[key] == plan, key)
            seen[key] = plan
        summary = read(folder / "snapshot_summary.csv")
        check(len(summary) == 2 * len(groups), "summary rows")
        for s in summary:
            group = groups[s["dataset"], s["method"]].values()
            gaps = [int(r[s["metric"]]) - int(r["OPT"]) for r in group]
            check(
                (len(gaps), gaps.count(0), sum(gaps), sum(int(r["OPT"]) for r in group))
                == tuple(int(s[k]) for k in ("cases", "hits", "gap", "sum_OPT"))
                and int(s["sum_OPT"]) + sum(gaps) == int(s["sum_J"]),
                s,
            )
        reports[folder.relative_to(TD).as_posix()] = dict(
            plans=len(rows),
            overlap=overlap,
            summary_rows=len(summary),
            provenance=provenance(folder, manifest),
        )
    for d in sorted({d for d, i in opt}):
        values = [v for (name, i), v in opt.items() if name == d]
        item = dict(cases=len(values), zero_OPT=values.count(0), sum_OPT=sum(values))
        if d != "fresh900":
            gains = [
                max(0, int(seen[d, i, "Ours"][2]) - int(seen[d, i, "EDD-Exact"][2]))
                for name, i in opt
                if name == d
            ]
            item.update(EDD_beats_archived_Ours=sum(x > 0 for x in gains), ordered_ticks_saved=sum(gains))
        details[d] = item
    bounds = sum(int(r["prefixes"]) for r in read(first / "bounds.csv"))
    check(bounds == read(first / "snapshot_manifest.json")["leaf_bounds_checked"], "bounds")
    times = read(first / "timetables.json")
    check(all(times[k]["mismatches"] == 0 for k in ("three_job_grid", "half_tick_random")), "timetables")
    return dict(
        unique_inputs=len(unique),
        unique_plans=len(seen),
        datasets=details,
        reports=reports,
        bound_prefixes=bounds,
        timetable_checks=times["three_job_grid"]["timetables"] + times["half_tick_random"]["timetables"],
    )


def main():
    result = dict(
        theory=theory(),
        prefix=prefix(),
        time_domain=snapshots(),
        sha256_relative_to_experiments=HASHES,
        limitations=[
            "Saved-file checks only. No new oracle, policy, benchmark or replay execution.",
            "Summary-only counts cannot certify individual trials. T1/T2 and prefix reports lack complete source manifests.",
            "Prefix reports duplicated in T1 are counted once. Raw exact_order checks do not evaluate guarded Ours.",
            "Manifest drift is reported separately. Keep v1 outcomes distinct from current planner, executor and timing results.",
            "EDD gains compare archived ordered costs only. The refinement sample lacks an archived EDD row.",
        ],
    )
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
