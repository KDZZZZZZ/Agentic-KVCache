"""Check the common candidate cohort without pooling CPU and GPU objectives."""
import ast
import csv
import json
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
import bench  # noqa: E402
import transfer  # noqa: E402
from candidate_eval import score  # noqa: E402

TRANSFER = ("ba60ff8747c1", "48b4fcd15cbd")
EXTRA = ("A", "TripleKV-Oracle")
METHODS = (*score.CONTROLS, *score.CANDIDATES, *EXTRA)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def transfer_rows(report):
    folder = transfer.HERE / "results" / report
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    require(meta["id"].startswith(report), "Wrong transfer report")
    transfer.verify_report(folder, meta["id"])
    rows = read_csv(folder / "runs.csv")
    require(meta["rows"] == len(rows) and meta["skips"] == 0, "Incomplete transfer")
    return rows, meta


def check_transfer():
    before, base = transfer_rows(TRANSFER[0])
    after, meta = transfer_rows(TRANSFER[1])
    for key in ("selection", "inputs", "driver", "profile", "stages"):
        require(meta[key] == base[key], "Changed transfer protocol " + key)
    require([r for r in after if r["method"] not in score.CANDIDATES] == before,
            "Changed transfer controls")
    groups: dict[str, list[dict]] = {"P1a": [], "P1b": [], "immediate": []}
    for r in after:
        if r["batch"] != "16" or r["method"] not in METHODS:
            continue
        immediate = r["stage"] == "immediate"
        require((immediate and r["protocol"] == "P1b" and 1 <= int(r["turn"]) <= 6)
                or (r["stage"] == "closed" and r["turn"] == "0"), "Unexpected stage")
        require(int(r["recoveries"]) == int(r["n"]) * (1 if immediate else 6), "Missing recovery")
        if r["method"] in score.CANDIDATES:
            require(r["dispatch"] == "Ours" and r["respect_order"] == r["refresh_on_return"] == "True",
                    "Candidate execution differs")
        groups["immediate" if immediate else r["protocol"]].append(dict(r, J_us=int(r["J_us"])))
    for label, count in (("P1a", 81), ("P1b", 324), ("immediate", 1944)):
        group = groups[label]
        anchor = {r["condition"]: r for r in group if r["method"] == "Ours"}
        require(len(anchor) == count and len(group) == count * len(METHODS)
                and len({(r["condition"], r["method"]) for r in group}) == len(group),
                "Missing or duplicate transfer condition " + label)
        fields = "dataset protocol pack n capacity cap_x speed_x delta turn".split()
        for row in group:
            ref = anchor[row["condition"]]
            require(all(row[k] == ref[k] for k in fields), "Transfer case mismatch")
    groups.pop("immediate")
    sources = {m: {k: v for k, v in meta["sources"][m].items() if not k.endswith("/e2.py")}
               for m in METHODS}
    return groups, sources, meta["inputs"]


def cpu_results():
    groups, sources, data = check_transfer()
    for label, (anchor, report, count) in score.PANELS.items():
        before, _ = score.read(label, anchor)
        after, meta = score.read(label, report)
        require(data == meta["data"] and all(sources[m] == meta["sources"][m] for m in METHODS),
                "P1 dataset or method version mismatch")
        checked = score.paired(after, before, count)
        checked.extend(dict(r, J_us=int(r["J_us"])) for r in after if r["method"] in EXTRA)
        groups[label.replace("p", "P")] = checked
    results = []
    for panel, group in groups.items():
        for row in bench.pairs(group, "J_us"):
            if row["control"] in score.CONTROLS and row["dataset"] == "ALL":
                results.append(dict(panel=panel, **row))
    return results, sources


def gpu_group(rows, n, sources):
    selected = [r for r in rows if r["dispatch"] == "overlap-v1" and r["initial"] == "ready"
                and r["pack"].startswith("copilot-test1-") and int(r["concurrency"]) == n]
    group = {r["policy"]: r for r in selected}
    require(set(group) == set(METHODS) and len(selected) == len(group),
            f"Incomplete or duplicate GPU cohort at {n}")
    for key in ("design_key", "pack", "warm_sha256", "prior_lcp_sha256", "token_lengths_sha256",
                "gpu_pool_tokens", "host_pool_tokens", "storage_files", "warm_jobs", "warm_missing"):
        require(len({r[key] for r in selected}) == 1, f"Different {key} at {n}")
    for name, r in group.items():
        require(int(r["restores_measured"]) == n and int(r["request_errors"]) == 0
                and r["storage_files"] == r["n_pages"], f"Invalid wave {n} {name}")
        if name != "A":
            require(r["p1_status"] == "verified" and int(r["p1_checked"]) > 0,
                    f"Unverified decisions {n} {name}")
        code = ast.literal_eval(r["planner_sha256"])
        if name == "TripleKV-Oracle":
            code.pop("triple.py")
        require(code == sources[name], f"Planner drift {n} {name}")
    return group


def main():
    cpu, sources = cpu_results()
    folder = LAB / "p3a_scale" / "results" / "b0e23345d0f4"
    file_meta = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    file_methods = set(METHODS) - {"TripleKV-Oracle"}
    require(file_meta["sources"] == {m: sources[m] for m in file_methods}, "P3a planner drift")
    for file, checksum in file_meta["files"].items():
        require(score.e.sha(folder / file) == checksum, "P3a result changed")
    file_rows = read_csv(folder / "summary.csv")
    times = {(int(r["n"]), r["policy"], int(r["repeat"])): int(r["J_us"]) for r in file_rows}
    require(len(file_rows) == len(times) == len(file_methods) * 12, "Incomplete P3a trials")
    rows = read_csv(LAB / "p3b_scale" / "summary.csv")
    gpu = {n: gpu_group(rows, n, sources) for n in (64, 128)}
    reverse = read_csv(LAB / "p3b_scale" / "reverse_controls.csv")
    refs = set(score.CONTROLS + EXTRA)
    require({r["policy"] for r in reverse} == refs, "Missing reverse controls")
    repeat = gpu_group(reverse + [r for r in rows if r["policy"] not in refs], 128, sources)
    summary = []
    for name in METHODS:
        line = {"method": name}
        for panel in ("P1a", "P1b", "P1c", "P1d"):
            for control in score.CONTROLS:
                field = f"{panel}_J_vs_{control}_pct"
                if name == control:
                    line[field] = 0
                else:
                    line[field] = next(r["reduction_pct"] for r in cpu if r["panel"] == panel
                                       and r["subject"] == name and r["control"] == control)
        for size in (12, 32, 64, 128):
            line[f"P3a_{size}_three_runs_us"] = (
                sum(times[size, name, i] for i in range(3)) if name in file_methods else ""
            )
        for n, group in (("64", gpu[64]), ("128_first_run", gpu[128]), ("128_reverse", repeat)):
            first = int(group[name]["sum_return_first_us"])
            line[f"P3b_{n}_first_us"] = first
            line[f"P3b_{n}_end_us"] = int(group[name]["sum_return_end_us"])
            for control in score.CONTROLS:
                ref = int(group[control]["sum_return_first_us"])
                line[f"P3b_{n}_first_vs_{control}_pct"] = round(100 * (1 - first / ref), 6)
        summary.append(line)
    bench.write_csv(score.HERE / "cpu_pairs.csv", cpu)
    bench.write_csv(score.HERE / "comparison.csv", summary)
    counts = {r["panel"]: r["conditions"] for r in cpu}
    print(f"Verified {sum(counts.values())} six-turn conditions, 1944 immediate cases, {len(times)} file runs "
          f"and {sum(map(len, gpu.values())) + len(reverse)} engine launches.")


if __name__ == "__main__":
    main()
