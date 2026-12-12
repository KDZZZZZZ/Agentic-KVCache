"""Recreate the single-page snapshot and closed-loop batch-size comparisons."""
import csv
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "kv_experiments" / "results"
OUTPUT = ROOT / "analysis" / "tables"
POLICIES = ("D", "E")
PACKS = ("test1", "test2", "test3")


def save(name, rows):
    with (OUTPUT / name).open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def batch_comparisons():
    grouped = defaultdict(dict)
    for pack in PACKS:
        for prefix, batch in (("paper_page_", 1), ("paper_", 16)):
            with (RESULTS / f"{prefix}{pack}.csv").open() as stream:
                for row in csv.DictReader(stream):
                    if row["stage"] != "closed" or row["policy"] not in POLICIES:
                        continue
                    if int(row["concurrency"]) != 12 or float(row["bw"]) != 1.0:
                        continue
                    assert int(row["batch"]) == batch and int(row["recoveries"]) == 72
                    runs = grouped[row["tier"], int(row["capacity"]), batch, row["policy"]]
                    assert pack not in runs
                    runs[pack] = row
    output = []
    for (tier, capacity, batch, policy), runs in sorted(grouped.items()):
        assert set(runs) == set(PACKS)
        output.append(dict(tier=tier, capacity_pages=capacity, batch=batch, policy=policy,
                           concurrency=12, bandwidth_multiplier=1, recoveries=216,
                           total_wait_ms=sum(int(r["J_us"]) for r in runs.values()) / 1000,
                           read_pages=sum(int(r["read_pages"]) for r in runs.values())))
    assert len(output) == 12
    save("executor_batch_comparison.csv", output)


def snapshot_comparisons():
    paired = defaultdict(dict)
    with (RESULTS / "e2.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["stage"] != "snapshot" or row["policy"] not in POLICIES:
                continue
            if row["batch"] != "1" or row["retention"] != "force" or float(row["u_factor"]) != 1.0:
                continue
            key = (row["pack"], int(row["concurrency"]), row["tier"], float(row["bw_x"]),
                   int(row["snapshot_turn"]))
            assert row["policy"] not in paired[key]
            paired[key][row["policy"]] = int(row["J_us"])
    output = []
    for (pack, concurrency, tier, bandwidth, turn), pair in sorted(paired.items()):
        assert set(pair) == set(POLICIES)
        output.append(dict(pack=pack, concurrency=concurrency, tier=tier, bandwidth_multiplier=bandwidth,
                           snapshot_turn=turn, D_us=pair["D"], E_us=pair["E"], E_minus_D_us=pair["E"]-pair["D"]))
    assert len(output) == 648
    save("executor_snapshot_pairs.csv", output)
    return (sum(r["E_minus_D_us"] < 0 for r in output), sum(r["E_minus_D_us"] == 0 for r in output),
            sum(r["E_minus_D_us"] > 0 for r in output))


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    batch_comparisons()
    lower, equal, higher = snapshot_comparisons()
    print(f"Paired single-page snapshots (E compared with D): {lower} lower, {equal} equal, {higher} higher.")
