"""Summarize the 19 supplemental planners on the locked P1c/P1d cases."""

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
sys.path.insert(0, str(LAB))
import bench  # noqa: E402
import engine as e  # noqa: E402

PANELS = {
    "p1c": ("2fa7a8bc7045", "49d2cbbb83c0", 197),
    "p1d": ("804bd6a46927", "72efe0ab4b44", 63),
}
INTERMEDIATE = {
    "p1c": ("11729f4986c4", "6b0ebaf66b75"),
    "p1d": ("5a3bccb2051c", "48b0e18c2d20"),
}
CONTROLS = ("MDD-Base", "Ours")
CASE_FIELDS = (
    "dataset",
    "data_sha256",
    "pack",
    "n",
    "cap_x",
    "speed_x",
    "capacity",
    "delta",
    "turn",
    "calibration",
)
CANDIDATES = (
    "Relocate-1",
    "Chain-Read",
    "Read-Guard",
    "Area-Guard",
    "Read-only",
    "First-Read",
    "Lazy-Prefix",
    "Keep-Due",
    "Head-Read",
    "Pair-Read",
    "Cut-Online",
    "Endpoint-Front",
    "Endpoint-Path",
    "Rank-Path",
    "Batch-Cut",
    "Batch-Unlocked",
    "Batch-Full",
    "Batch-Reserve",
    "Cut-Reserve",
)


def read(panel, report):
    folder = LAB / "results" / f"formal-{panel}" / report
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    if meta["id"][:12] != report or meta["metric"] != "J_us":
        raise ValueError(f"Wrong report: {folder}")
    for name, sha in meta["files"].items():
        if e.sha(folder / name) != sha:
            raise ValueError(f"Changed file: {folder / name}")
    with (folder / "runs.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != meta["rows"]:
        raise ValueError(f"Wrong row count: {folder}")
    return rows, meta


def paired(rows, original, count):
    locked = {(r["method"], r["condition"]): r for r in original}
    cases = {r["condition"] for r in original}
    expected = set(locked) | {(m, c) for m in CANDIDATES for c in cases}
    actual = {(r["method"], r["condition"]) for r in rows}
    if len(cases) != count or expected != actual or len(actual) != len(rows):
        raise ValueError("Incomplete or duplicate pairing")
    result = []
    for r in rows:
        method, case = r["method"], r["condition"]
        if (method, case) in locked:
            old = locked[method, case]
            # Wall-clock timings can differ on a fresh machine.
            if any(old[k] != r[k] for k in old if k not in ("plan_cpu_ms", "origin")):
                raise ValueError(f"Changed control: {method} {case}")
        if method not in CONTROLS + CANDIDATES:
            continue
        ref = locked["Ours", case]
        if any(r[k] != ref[k] for k in CASE_FIELDS):
            raise ValueError(f"Changed workload: {method} {case}")
        if int(r["recoveries"]) != 6 * int(r["n"]) or r["batch"] != "16" or r["turn"] != "0":
            raise ValueError(f"Incomplete six-turn run: {method} {case}")
        if method in CANDIDATES and any(r[k] != ref[k] for k in ("mode", "refresh", "protect")):
            raise ValueError(f"Different execution: {method} {case}")
        result.append(dict(r, J_us=int(r["J_us"])))
    return result


def main():
    scores, losses = [], []
    versions: dict[str, str] = {}
    for panel, (anchor, report, count) in PANELS.items():
        original, base = read(panel, anchor)
        rows, meta = read(panel, report)
        if meta["data"] != base["data"] or meta["files"]["skipped.csv"] != base["files"]["skipped.csv"]:
            raise ValueError(f"Different input or eligibility: {panel}")
        selected = paired(rows, original, count)
        for version in INTERMEDIATE[panel]:
            prior, intermediate = read(panel, version)
            if any(meta["sources"][m] != src for m, src in intermediate["sources"].items()):
                raise ValueError(f"Source changed since {panel} report {version}")
            paired(rows, prior, count)
        for name in CONTROLS + CANDIDATES:
            digest = e.digest(meta["sources"][name])
            if versions.setdefault(name, digest) != digest:
                raise ValueError(f"Different code across protocols: {name}")
        index = {(r["method"], r["condition"]): r for r in selected}
        for pair in bench.pairs(selected, "J_us"):
            m, control, source = pair["subject"], pair["control"], pair["dataset"]
            if control not in CONTROLS or m == "MDD-Base":
                continue
            group = [r for r in selected if r["method"] == m and source in ("ALL", r["dataset"])]
            scores.append(
                dict(
                    panel=panel,
                    report=report,
                    **pair,
                    sources_sha256=versions[m],
                    ms_per_plan=mean_ms(group),
                    control_ms_per_plan=mean_ms(index[control, r["condition"]] for r in group),
                )
            )
            if source != "ALL":
                continue
            for r in group:
                other = index[control, r["condition"]]["J_us"]
                if r["J_us"] > other:
                    keys = ("condition", "dataset", "pack", "n", "cap_x", "speed_x", "J_us")
                    losses.append(
                        dict(
                            panel=panel,
                            subject=m,
                            control=control,
                            **{k: r[k] for k in keys},
                            control_us=other,
                            extra_us=r["J_us"] - other,
                        )
                    )
    bench.write_csv(HERE / "scores.csv", scores)
    bench.write_csv(HERE / "losses.csv", sorted(losses, key=lambda r: -r["extra_us"]))


def mean_ms(rows):
    group = list(rows)
    plans = sum(int(r["replans"]) for r in group)
    ms = sum(float(r["plan_cpu_ms"]) for r in group)
    return round(ms / plans, 6) if plans else ""


if __name__ == "__main__":
    main()
