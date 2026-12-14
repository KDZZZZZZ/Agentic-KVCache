"""Read and check RF-Cut panels. Percentages always use ratios of totals."""

from collections import defaultdict
import csv

from evaluate import CAL_METHODS, CONTROL, HERE, NAME, e, grid, prior, w
from scale import METHODS

CAL = "9d7da39a8340"
FULL = "d4d178ea1db2"
SCALE = "bc2107a06bde"
REF = {
    "RF@auto": "old_auto_us",
    "Ours": "ours_us",
    w.ONE: "single_us",
    "MDD-Base": "mdd_us",
}


def read(version, table):
    folder = HERE / version / "results"
    lock = grid.matrix.read(folder / "manifest.json")
    if any(e.sha(e.ROOT / k) != v for k, v in lock["code"].items()):
        raise ValueError("different planner or driver")
    path = folder / (table + ".csv")
    if e.sha(path) != lock["files"][path.name]:
        raise ValueError("changed results")
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if (
            int(r["partial_reads"])
            or int(r["peak_pages"]) > int(r["capacity"])
            or int(r["recoveries"])
            != int(r["n"]) * (1 if table == "P1b-immediate" else 6)
        ):
            raise ValueError("wrong execution")
    return rows


def matched(version, tab, expected, n):
    buckets: dict[tuple, dict] = defaultdict(dict)
    for r in read(version, tab):
        case = tuple(
            r.get(k)
            for k in (
                "dataset",
                "pack",
                "offset",
                "n",
                "cap_x",
                "speed_x",
                "capacity",
                "delta",
            )
        )
        if r["method"] in buckets[case]:
            raise ValueError("repeated measurement")
        buckets[case][r["method"]] = r
    if len(buckets) != n:
        raise ValueError("missing cases")
    for by_method in buckets.values():
        if set(by_method) != set(expected):
            raise ValueError("missing controls")
        subj = by_method[NAME].copy()
        for name, column in REF.items():
            if name in by_method:
                subj[column] = by_method[name]["J_us"]
        subj["ours_pages"] = by_method["Ours"]["read_pages"]
        subj["old_auto_pages"] = by_method["RF@auto"]["read_pages"]
        yield subj


def compare(panel, group, rows, refs):
    if not rows:
        raise ValueError("empty panel")

    def total(key):
        return sum(int(r[key]) for r in rows)

    seeds = len({r.get("seed", 0) for r in rows})
    scores = total("J_us")
    for name, field in refs.items():
        reference = total(field)
        gaps = [int(r[field]) - int(r["J_us"]) for r in rows]
        yield dict(
            panel=panel,
            group=group,
            control=name,
            conditions=len(rows) // seeds,
            seeds=seeds,
            total_s=round(scores / 1e6 / seeds, 6),
            control_s=round(reference / 1e6 / seeds, 6),
            reduction_pct=round(100 * (1 - scores / reference), 6) if reference else "",
            wins=sum(x > 0 for x in gaps),
            ties=gaps.count(0),
            losses=sum(x < 0 for x in gaps),
            max_saving_s=max(0, max(gaps)) / 1e6,
            max_extra_s=max(0, -min(gaps)) / 1e6,
            read_pages=total("read_pages"),
            ours_pages=total("ours_pages"),
            old_auto_pages=total("old_auto_pages"),
            mean_plan_ms=round(
                sum(float(r["plan_cpu_ms"]) for r in rows) / total("replans"), 6
            ),
        )


def scores():
    controls = prior.verified(CONTROL)
    inputs = {}
    refs = REF | {"RF@4096": "old_4096_us", "RF@16": "old_16_us"}
    for section in (*grid.PANELS, "P1b-immediate", "P1e"):
        rows = read(FULL, section)
        inputs[section] = rows
        for r in rows:
            group = controls.pop((section, r["scenario"], int(r["seed"]), prior.key(r)))
            if any(group[m]["J_us"] != r[col] for m, col in refs.items()):
                raise ValueError("different prior result")
        if section == "P1e":
            for signal in w.SCENARIOS:
                yield from compare(
                    section, signal, [r for r in rows if r["scenario"] == signal], refs
                )
        else:
            yield from compare(section, "ALL", rows, refs)
            for name in sorted({r["dataset"] for r in rows}):
                yield from compare(
                    section, name, [r for r in rows if r["dataset"] == name], refs
                )
    if controls:
        raise ValueError("unmatched prior cases")
    yield from compare("P1a-d", "ALL", sum((inputs[k] for k in grid.PANELS), []), refs)
    panels = list(matched(CAL, "cal", CAL_METHODS, 48))
    for label, sizes in (
        ("12-32", {12, 32}),
        ("64", {64}),
        ("128", {128}),
        ("256", {256}),
    ):
        yield from compare(
            "cal",
            label,
            [r for r in panels if int(r["n"]) in sizes],
            {m: k for m, k in REF.items() if m != "MDD-Base"},
        )
    rows = list(matched(SCALE, "scale", METHODS, 84))
    for key in ("ALL", "first", "disjoint", "test1", "test2", "test3"):
        sample = [
            r
            for r in rows
            if key == "ALL"
            or r["pack"] == key
            or (key == "first" and r["offset"] == "0")
            or (key == "disjoint" and r["offset"] != "0")
        ]
        yield from compare("256", key, sample, REF)


if __name__ == "__main__":
    table = list(scores())
    target = HERE / "results"
    target.mkdir(exist_ok=True)
    grid.bench.write_csv(target / "summary.csv", table)
    for r in table:
        if (
            r["group"] == "ALL"
            or r["panel"] == "256"
            and r["group"] in ("first", "disjoint")
        ):
            print(
                *(
                    r[k]
                    for k in (
                        "panel",
                        "group",
                        "control",
                        "total_s",
                        "control_s",
                        "reduction_pct",
                        "wins",
                        "ties",
                        "losses",
                    )
                )
            )
