"""Check condition keys and compute direct paired changes, including negative cases."""

import csv
from collections import defaultdict

from validate_batch import OUT, write


def results():
    groups: dict[tuple, dict] = defaultdict(dict)
    for kind in (
        "reserve",
        "observed",
        "partitions",
        "cut_online",
        "cut_reserve",
        "crossfit",
        "conditional",
    ):
        with (OUT / (kind + "_replays.csv")).open(encoding="utf8") as f:
            for row in csv.DictReader(f):
                protocol, label = kind, row["group"]
                if kind.startswith("cut_"):
                    protocol, label = label.split("-", 1)
                if row["method"] not in (
                    "Ours",
                    "Batch-Reserve",
                    "Cut-Online",
                    "Cut-Reserve",
                ):
                    continue
                key = (
                    protocol,
                    label,
                    row["data"],
                    int(row["start"]),
                    int(row["n"]),
                    float(row["cap_x"]),
                    int(row["capacity"]),
                    int(row["delta"]),
                )
                assert row["method"] not in groups[key]
                groups[key][row["method"]] = row
    assert len(groups) == 324 * 2 + 108 * 3
    for key, rs in groups.items():
        assert len(rs) == 4
        for row in rs.values():
            assert int(rs["Ours"]["J_us"]) - int(row["J_us"]) == int(row["saved_us"])
            assert int(row["recoveries"]) == key[4] * 6
    return groups


def paired(grid):
    for protocol, part, size in (
        ("reserve", "all", 324),
        ("observed", "all", 324),
        ("partitions", "all", 108),
        ("history", "all", 432),
        ("crossfit", "all", 108),
        ("conditional", "all", 108),
        ("reserve", "additional", 132),
        ("observed", "additional", 132),
    ):
        data = [
            rs
            for (p, group, *_), rs in grid.items()
            if (
                p == protocol
                or (protocol == "history" and p in ("observed", "partitions"))
            )
            and (part == "all" or group in ("offgrid", "resample"))
        ]
        assert len(data) == size
        for method, parent in (
            ("Batch-Reserve", "Ours"),
            ("Cut-Online", "Ours"),
            ("Cut-Reserve", "Ours"),
            ("Cut-Reserve", "Cut-Online"),
        ):
            ref = sum(int(rs[parent]["J_us"]) for rs in data)

            def delta(field):
                return [int(rs[parent][field]) - int(rs[method][field]) for rs in data]

            s, tail = delta("J_us"), delta("p99_us")
            yield dict(
                protocol=protocol,
                subset=part,
                n_conditions=size,
                method=method,
                baseline=parent,
                reference_us=ref,
                J_us=ref - sum(s),
                saved_us=sum(s),
                reduction_pct=100 * sum(s) / ref,
                wins=sum(i > 0 for i in s),
                ties=s.count(0),
                losses=sum(i < 0 for i in s),
                worst_extra_us=max(0, -min(s)),
                best_saved_us=max(s),
                omit_best_saved_us=sum(s) - max(s),
                extra_read_pages=-sum(delta("read_pages")),
                p99_wins=sum(i > 0 for i in tail),
                p99_losses=sum(i < 0 for i in tail),
                worst_p99_extra_us=max(0, -min(tail)),
                max_cell_p95_plan_us=max(
                    float(rs[method]["plan_p95_us"]) for rs in data
                ),
            )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use standard Python without -O")
    write("paired_summary.csv", list(paired(results())))
