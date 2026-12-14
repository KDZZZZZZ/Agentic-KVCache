"""Rebuild the original P1 selection tables from pinned reports, without simulation."""

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
ROOT = LAB.parents[1]
EXTERNAL = {"A", "MDD-Base", "TripleKV-Oracle", "Nalar", "CacheWise", "RR-Evict",
            "TokenCake", "Continuum", "MIA-style"}
EXECUTION = {"Forecast", "Feedback", "Ours+MDD-dispatch"}
PANELS = {"P1a": 81, "P1b": 324, "P1c": 197, "P1d": 63}
SOURCES = {
    "transfer/results": ("48b4fcd15cbd", "23bc4e6e764a", "35bc103aab36"),
    "results/formal-p1c": ("49d2cbbb83c0", "020c9e262640", "147371ab9ce6", "150436f2b450"),
    "results/formal-p1d": ("72efe0ab4b44", "4a2a5735309e", "1d2a0806f44b"),
    "results/supplement-search": ("829fce5b07b9",),
    "prediction/results": ("1f480a64b0e9", "5fce9b95299a"),
    "closed_loop/results": ("all-14c0c0044c4d", "all-cf30cb2f6a05"),
}
DISPATCH = "../time-domain/dispatch-study/results/dispatch_holdout.csv"
METRICS = ("J_us", "read_pages", "replans", "recoveries")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load():
    cases: dict[tuple, dict] = defaultdict(dict)
    sources: dict[tuple, str] = {}
    inputs: dict[str, str] = {}
    scenarios: dict[str, list] = {}
    provenance = []
    reports = [(kind, LAB / kind / version / "runs.csv")
               for kind, versions in SOURCES.items() for version in versions]
    reports.append(("dispatch", LAB / DISPATCH))
    for kind, path in reports:
        special = kind in ("dispatch", "closed_loop/results")
        manifest = path.with_suffix(".json") if kind == "dispatch" else path.parent / "manifest.json"
        lock = json.loads(manifest.read_bytes())
        expected = lock["sha256"] if kind == "dispatch" else lock["files"]["runs.csv"]
        require(sha(path) == expected, f"changed runs: {path}")
        if not inputs:
            inputs = lock["inputs"]
            for data, checksum in inputs.items():
                require(sha(ROOT / data) == checksum, f"changed input: {data}")
        if not special:
            if kind == "prediction/results":
                require(sorted(lock["inputs"]) == sorted(inputs.values()), "different P1e inputs")
                if scenarios:
                    require(scenarios == lock["scenarios"], "different prediction designs")
                scenarios = lock["scenarios"]
            else:
                require(lock.get("data", lock.get("inputs")) == inputs, "different P1 inputs")
            for name, files in lock.get("methods", lock.get("sources")).items():
                for file, fingerprint in files.items():
                    require(sources.setdefault((name, file), fingerprint) == fingerprint,
                            f"incompatible source: {name}, {file}")
        with path.open(encoding="utf8", newline="") as f:
            added = 0
            for r in csv.DictReader(f):
                if r.get("batch", "16") != "16":
                    require(kind == "transfer/results" and r["batch"] == "1", "unknown batch")
                    continue
                if kind == "transfer/results":
                    panel = r["protocol"] if r["stage"] == "closed" else "P1b-immediate"
                elif special:
                    panel = r["panel"]
                else:
                    panel = {"results/formal-p1c": "P1c", "results/formal-p1d": "P1d",
                             "prediction/results": "P1e", "results/supplement-search": "P1a"}[kind]
                scenario, seed = r.get("scenario", "original"), int(r.get("seed", 0))
                method = r.get("method", "Ours+MDD-dispatch")
                n, turn = int(r["n"]), int(r.get("turn", 0))
                require((1 <= turn <= 6 if panel == "P1b-immediate" else turn == 0)
                        and int(r["recoveries"]) == n * (1 if turn else 6), "incomplete recovery")
                if "data_sha256" in r:
                    require(r["data_sha256"] in inputs.values(), "unknown data source")
                case = (panel, scenario, seed, r["dataset"], r["pack"], n, float(r["cap_x"]),
                        float(r["speed_x"]), int(r["capacity"]), int(r["delta"]), turn)
                group = cases[case]
                if special:
                    require(method in EXECUTION and r["ours_us"] == group["Ours"]["J_us"]
                            and r["mdd_us"] == group["MDD-Base"]["J_us"], "unmatched execution variant")
                if method in group:
                    require(all(group[method][m] == r[m] for m in METRICS),
                            f"conflicting repeated control: {method} {case}")
                    continue
                group[method] = r
                added += 1
        provenance.append(dict(path=path.resolve().relative_to(ROOT).as_posix(), sha256=expected,
                               new_rows=added, manifest_sha256=sha(manifest)))
    dimensions = {**PANELS, "P1b-immediate": 1944, "P1e": 18}
    panels: dict[tuple, dict] = defaultdict(dict)
    for case, group in cases.items():
        panel, scenario, seed, *_ = case
        if panel == "P1e":
            require(case[5] == 128 and case[6] in (.75, 1.) and case[7] == 1, "wrong P1e subset")
            ref = cases["P1d", "original", 0, *case[3:]]
            for name, r in group.items():
                require(r["clean"] == ref[name]["record"], "missing matched P1d record")
                if scenario == "clean":
                    require(all(r[m] == ref[name][m] for m in METRICS), "P1e clean mismatch")
        panels[panel, scenario][case] = group
    require(set(panels) == {(p, "original") for p in dimensions if p != "P1e"} |
            {("P1e", s) for s in scenarios}, "missing panels")
    for (panel, scenario), rows in panels.items():
        seeds = scenarios[scenario][2] if panel == "P1e" else [0]
        conditions = {k[3:] for k in rows}
        require(len(conditions) == dimensions[panel] and set(rows) == {
            (panel, scenario, seed, *c) for c in conditions for seed in seeds}, "incomplete pairing")
        signatures = {frozenset(g) for g in rows.values()}
        require(len(signatures) == 1 and EXTERNAL | {"Ours"} <= next(iter(signatures)),
                f"unmatched algorithms in {panel}")
    clean = panels["P1e", "clean"]
    for (panel, scenario), rows in panels.items():
        if panel == "P1e":
            require({k[3:] for k in rows} == {k[3:] for k in clean}
                    and set(next(iter(rows.values()))) == set(next(iter(clean.values()))),
                    "different P1e inputs or methods")
    panels["P1a-d", "original"] = {k: group for k, group in cases.items() if k[0] in PANELS}
    return panels, provenance


def describe(case):
    panel, scenario, seed, dataset, pack, n, cap, speed, _, _, turn = case
    parts = [panel, dataset, pack, f"N={n}", f"cap={cap:g}", f"speed={speed:g}"]
    if turn:
        parts.append(f"turn={turn}")
    if scenario != "original":
        parts.extend((scenario, f"seed={seed}"))
    return " ".join(parts)


def gain(value, ref):
    return round(100 * (1 - value / ref), 6) if ref else ""


def summarize(panel, scenario, dataset, groups, clean):
    sample = {k: v for k, v in groups.items() if dataset in ("ALL", k[3])}
    algorithms = set.intersection(*(set(g) for g in sample.values()))
    seeds = len({k[2] for k in sample})
    for name in sorted(algorithms):
        rows = [g[name] for g in sample.values()]
        total = sum(int(r["J_us"]) for r in rows)
        pages = sum(int(r["read_pages"]) for r in rows)
        replans = sum(int(r["replans"]) for r in rows)
        cpu: float | str = ""
        if replans and all(r.get("plan_cpu_ms") for r in rows):
            cpu = round(sum(float(r["plan_cpu_ms"]) for r in rows) / replans, 6)
        kind = "external" if name in EXTERNAL else "execution" if name in EXECUTION else "internal"
        row = dict(panel=panel, scenario=scenario, dataset=dataset, method=name, kind=kind,
                   conditions=len(sample)//seeds, seeds=seeds, pairs=len(sample),
                   total_s=round(total/seeds/1e6, 6), read_pages=round(pages/seeds, 3),
                   replans=round(replans/seeds, 3), mean_plan_ms=cpu, vs_clean_pct="",
                   recoveries=sum(int(r["recoveries"]) for r in rows)//seeds)
        if panel == "P1e":
            original = sum(int(clean[("P1e", "clean", 0, *k[3:])][name]["J_us"]) for k in sample)
            row["vs_clean_pct"] = gain(total, original)
        for label, control in (("mdd", "MDD-Base"), ("ours", "Ours")):
            gaps = {k: int(g[name]["J_us"]) - int(g[control]["J_us"]) for k, g in sample.items()}
            row[f"gain_{label}_pct"] = gain(total, total - sum(gaps.values()))
            row[f"wins_{label}"] = sum(v < 0 for v in gaps.values())
            row[f"ties_{label}"] = sum(v == 0 for v in gaps.values())
            row[f"losses_{label}"] = sum(v > 0 for v in gaps.values())
            row[f"zero_ties_{label}"] = sum(not gap and int(sample[k][name]["J_us"]) == 0
                                             for k, gap in gaps.items())
            worst = max(gaps, key=gaps.__getitem__)
            row[f"worst_extra_{label}_s"] = max(0, gaps[worst]) / 1e6
            row["worst_case" if label == "mdd" else "worst_case_ours"] = (
                describe(worst) if gaps[worst] > 0 else "")
            # Test dependence on the largest absolute saving. Remove every seed of that condition.
            by_case: dict[tuple, int] = defaultdict(int)
            by_seed: dict[int, list[int]] = defaultdict(lambda: [0, 0])
            for k, diff in gaps.items():
                by_case[k[:2] + k[3:]] += diff
                by_seed[k[2]][0] += int(sample[k][name]["J_us"])
                by_seed[k[2]][1] += int(sample[k][control]["J_us"])
            best = min(by_case, key=by_case.__getitem__)
            removed = sum(int(group[name]["J_us"]) for k, group in sample.items()
                          if k[:2] + k[3:] == best)
            row[f"gain_{label}_without_best_pct"] = (
                gain(total - removed, total - sum(gaps.values()) - removed + by_case[best])
                if by_case[best] < 0 else "")
            ranges = [gain(a, b) for a, b in by_seed.values() if b]
            row[f"gain_{label}_seed_min_pct"] = min(ranges) if len(ranges) == seeds > 1 else ""
            row[f"gain_{label}_seed_max_pct"] = max(ranges) if len(ranges) == seeds > 1 else ""
        yield row


def write(filename, rows):
    with (HERE / filename).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    panels, provenance = load()
    rows = [r for (p, s), sample in panels.items()
            for dataset in ("ALL", "Copilot", "FreeInferenceXL", "TraceLabXL")
            for r in summarize(p, s, dataset, sample, panels["P1e", "clean"])]
    whole = [r for r in rows if r["dataset"] == "ALL"]
    write("p1.csv", whole)
    write("p1_source.csv", [r for r in rows if r["dataset"] != "ALL"])
    write("p1_inputs.csv", provenance)
    print(len(whole), "rows,", len({r["method"] for r in whole}), "methods,",
          sum(r["panel"] == "P1a-d" for r in whole), "fully paired")


if __name__ == "__main__":
    main()
