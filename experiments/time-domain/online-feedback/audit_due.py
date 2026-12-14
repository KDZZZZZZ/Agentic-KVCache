"""Pair both finalists with Ours by condition and verify all baseline identities."""

import csv

from audit_pairs import results
from validate_batch import OUT, write

METHODS = ("Due-Short", "Due-Exchange")
SOURCES = (
    "due_history",
    "due_folds",
    "due_exact",
    "due_extra",
    "exchange",
    "exchange_extra",
    "confirm",
)
SETS = {
    "original_history": ("observed", "partitions"),
    "two_fold_32": ("crossfit", "conditional"),
    "two_fold_24": ("extra24", "conditional24"),
    "confirmation_32": ("confirm32", "conditional32"),
    "exact_gap": ("reserve",),
}


def paired():
    locked = results()
    grid: dict[tuple, dict] = {}
    for label in SOURCES:
        with (OUT / (label + "_replays.csv")).open(encoding="utf8") as f:
            for r in csv.DictReader(f):
                method = r["method"]
                if method not in (*METHODS, "Ours"):
                    continue
                key = (
                    r["group"],
                    r["cohort"],
                    r["data"],
                    int(r["start"]),
                    int(r["n"]),
                    float(r["cap_x"]),
                    int(r["capacity"]),
                    int(r["delta"]),
                )
                row = grid.setdefault(key, {})
                if key in locked:
                    row["Ours"] = locked[key]["Ours"]
                if method in row:
                    assert method == "Ours"
                    assert all(
                        row[method][k] == r[k]
                        for k in ("J_us", "p99_us", "read_pages", "replans")
                    )
                row[method] = r
    assert len(grid) == 1404
    for key, data in grid.items():
        assert set(data) == {"Ours", *METHODS}
        ref = data["Ours"]
        for name in METHODS:
            r = data[name]
            assert int(r["recoveries"]) == 6 * key[4]
            assert (
                int(ref["J_us"])
                == int(r["reference_us"])
                == int(r["J_us"]) + int(r["saved_us"])
            )
            assert int(ref["read_pages"]) + int(r["extra_reads"]) == int(
                r["read_pages"]
            )
            assert int(ref["p99_us"]) + int(r["p99_change_us"]) == int(r["p99_us"])
    return grid


def report(grid):
    for label, keys in SETS.items():
        selected = [r for k, r in grid.items() if k[0] in keys]
        assert len(selected) == {"original_history": 432, "exact_gap": 324}.get(
            label, 216
        )
        for name in METHODS:
            rows = [r[name] for r in selected]
            diff = [int(r["saved_us"]) for r in rows]
            ref = sum(int(r["reference_us"]) for r in rows)
            yield dict(
                protocol=label,
                method=name,
                conditions=len(diff),
                reference_us=ref,
                J_us=ref - sum(diff),
                saved_us=sum(diff),
                reduction_pct=100 * sum(diff) / ref,
                wins=sum(x > 0 for x in diff),
                ties=diff.count(0),
                losses=sum(x < 0 for x in diff),
                worst_extra_us=max(0, -min(diff)),
                omit_best_us=sum(diff) - max(diff),
                extra_reads=sum(int(r["extra_reads"]) for r in rows),
                worst_p99_extra_us=max(0, max(int(r["p99_change_us"]) for r in rows)),
                max_cell_p95_us=max(float(r["plan_p95_us"]) for r in rows),
            )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use standard Python without -O")
    write("due_pairs.csv", list(report(paired())))
