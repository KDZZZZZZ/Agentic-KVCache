"""Intervene in each changed-total historical cell, always on a common prefix."""

import csv

from switch_reserve import explain
from validate_batch import OUT, q, write


def decompose():
    with (OUT / "exchange_replays.csv").open(encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            group = row["group"]
            if group not in ("observed", "partitions") or not int(row["saved_us"]):
                continue
            key = (
                group,
                row["cohort"],
                row["data"],
                int(row["start"]),
                int(row["n"]),
                float(row["cap_x"]),
                int(row["capacity"]),
                int(row["delta"]),
            )
            expected = {"Ours": {"J_us": row["reference_us"]}, "Due-Exchange": row}
            effects = list(explain(key, expected, "Ours", "Due-Exchange"))
            assert sum(r["saved_us"] for r in effects) == int(row["saved_us"])
            for r in effects:
                assert r["new_F_us"] < r["old_F_us"]
                assert r["new_zero_us"] <= r["old_zero_us"]
                assert r["new_due_us"] <= r["old_due_us"]
                assert not r["new_w_us"] and r["new_missing"] < r["old_missing"]
                yield r


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use standard Python without -O")
    q.selection.verify_lock()
    rows = list(decompose())
    write("exchange_switch.csv", rows)
    print(len(rows), sum(r["saved_us"] for r in rows))
