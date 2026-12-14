"""Verify saved reports against locked cost controls without executing any planner."""

import csv
import sys
from functools import lru_cache
from pathlib import Path

import replay
from replay import e, matrix


@lru_cache(maxsize=5)
def cases(scope):
    return list(replay.calibration()) if scope == "cal" else replay.holdout(scope)


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=1)
def historical():
    """Recover the old coupled ablation too, without assigning its gains to either switch."""
    controls = {}
    replay.overview.read("执行")
    for panel in (*replay.PANELS, "执行"):
        source = e.LAB / replay.overview.PANELS[panel][0] / "runs.csv"
        target = "NoProtection" if panel == "执行" else "Ours"
        for r in read(source):
            if (r["method"] != target or r["turn"] != "0" or r["batch"] != "16"
                    or r.get("protocol", panel) != panel or r.get("stage", "closed") != "closed"):
                continue
            key = panel, r["dataset"], r["pack"], int(r["n"]), int(r["capacity"]), int(r["delta"])
            if key in controls:
                raise ValueError("Duplicate historical condition")
            controls[key] = r
    return controls


def verify(folder):
    if folder.name.startswith("mae-"):
        import heldout_mae

        scores = heldout_mae.results()
        meta = matrix.read(folder / "manifest.json")
        if meta["scope"] != "mae" or meta["files"] != {"test.csv": e.sha(folder / "test.csv")}:
            raise ValueError("Duration report changed")
        key = e.digest([meta["sources"], scores])[:12]
        expected_scores = [{k: str(v) for k, v in row.items()} for row in scores]
        if folder.name != "mae-" + key or read(folder / "test.csv") != expected_scores:
            raise ValueError("Duration predictions differ")
        return len(scores)
    meta = matrix.read(folder / "manifest.json")
    files = meta.pop("files")
    scope = meta["scope"]
    expected_files = {"folds.csv"} if scope == "cv" else {"runs.csv", "summary.csv", "regressions.csv"}
    if set(files) != expected_files:
        raise ValueError("Unexpected file list")
    if any(e.sha(folder / name) != sha for name, sha in files.items()):
        raise ValueError(f"Changed file in {folder}")
    if folder.name != scope + "-" + e.digest(meta)[:12]:
        raise ValueError("Manifest identity mismatch")
    if scope == "cv":
        rows = read(folder / "folds.csv")
        if len(rows) != 12 or meta["inputs"] != replay.select_main.RULE["input_hashes"]:
            raise ValueError("Unexpected calibration set")
        for data in replay.select_main.SOURCES:
            subset = [r for r in rows if r["data"] == data]
            size = len(replay.select_main.calibration(data)[0])
            if (sorted(int(r["fold"]) for r in subset) != list(range(4))
                    or sum(int(r["eval_sessions"]) for r in subset) != size
                    or any(int(r["observations"]) != 6 * int(r["eval_sessions"])
                           or int(r["train_sessions"]) + int(r["eval_sessions"]) != size for r in subset)):
                raise ValueError("Invalid calibration folds")
        return len(rows)
    expected = {}
    for case, _, ref in cases(scope):
        for name, options in meta["variants"].items():
            spec = dict(case=case, method=name, execution=dict(turn=0), options=options, sources=meta["sources"])
            expected[e.digest(spec)] = (case, ref, name, options)
    if meta["records"] != list(expected) or meta["references"] != e.digest({k: t[1] for k, t in expected.items()}):
        raise ValueError("References or protocol drift")
    rows = read(folder / "runs.csv")
    if [r["record"] for r in rows] != list(expected):
        raise ValueError("Incomplete or duplicate records")
    typed = []
    regressions = []
    for r in rows:
        c, ref, name, options = expected[r["record"]]
        j = int(r["J_us"])
        fields = dict(**c, **ref, method=name, **options, extra_ours_us=j-ref["ours_us"],
                      extra_best_us="" if scope == "cal" else j-ref["best_us"], recoveries=6*c["n"])
        if any(r[k] != str(v) for k, v in fields.items()) or not 0 <= int(r["peak_pages"]) <= c["capacity"] or j < 0:
            raise ValueError(f"Invalid run {r['record']}")
        if name == "PlanProtected" and j != ref["ours_us"]:
            raise ValueError(f"Archived execution differs for {c}")
        if (name == "PlanProtected" and scope != "cal") or (
                name == "DemandUnprotected" and c["panel"] in ("P1c", "P1d")):
            panel = c["panel"] if name == "PlanProtected" else "执行"
            old = historical()[panel, c["dataset"], c["pack"], c["n"], c["capacity"], c["delta"]]
            if any(r[k] != old[k] for k in ("J_us", "read_pages", "replans", "makespan_us", "sum_jct_us")):
                raise ValueError(f"Archived replay mismatch for {name} at {c}")
        if j > ref["ours_us"] or (scope != "cal" and j > ref["best_us"]):
            regressions.append(r)
        typed.append(dict(**fields, J_us=j, plan_cpu_ms=float(r["plan_cpu_ms"]), replans=int(r["replans"]),
                          replay_wall_ms=float(r["replay_wall_ms"])))
    if regressions != read(folder / "regressions.csv"):
        raise ValueError("Regression filter differs")
    if read(folder / "summary.csv") != [{k: str(v) for k, v in s.items()} for s in replay.summarize(typed)]:
        raise ValueError("Summary differs")
    return len(rows)


if __name__ == "__main__":
    targets = [Path(x) for x in sys.argv[1:]] or sorted(p for p in (replay.HERE / "results").iterdir() if p.is_dir())
    for target in targets:
        folder = target if target.is_dir() else target.parent
        print(folder.name, verify(folder), "verified")
