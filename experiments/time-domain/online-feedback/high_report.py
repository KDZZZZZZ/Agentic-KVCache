"""Verify and pair the six-turn high-concurrency runs, without pooling reused inputs."""

import argparse
import csv
from statistics import median

from high_replay import NAMES
from validate_batch import OUT, e, q, write

SIZES = (128, 256, 512, 1024)
CHECK = ("Ours", "Tie-Release", "Tie-Adjacent")
SEED = 951031
CONFIRM = (1390427, 1390429, 1390433)
STABILITY = tuple(range(1729011, 1729019))
TIMING = {"plan_cpu_ms", "plan_p95_us", "replay_wall_ms"}


def read(n, scale, name, seed=None, impl="native"):
    prefix = "" if seed is None else f"shuffle{seed}_"
    path = OUT / "high" / f"{prefix}{impl}_{n}_{scale:g}_{name}.csv"
    with path.open(encoding="utf8") as stream:
        (row,) = csv.DictReader(stream)
    assert row["data"] == "copilot" and row["method"] == name and row["impl"] == impl
    assert int(row["n"]) == n and float(row["cap_x"]) == scale
    assert row.get("seed") == (None if seed is None else str(seed))
    assert int(row["max_pending"]) == n and int(row["recoveries"]) == 6 * n
    assert 0 < int(row["peak_pages"]) <= int(row["capacity"])
    assert (
        0 <= int(row["returned_first"]) <= int(row["with_read"]) <= int(row["replans"])
    )
    assert 0 <= int(row["shorter_due"]) <= int(row["with_read"])
    assert len(bytes.fromhex(row["plan_digest"])) == 32
    assert all(float(row[k]) > 0 for k in TIMING)
    return row


def grids():
    yield None, NAMES, (0.5, 0.75, 1.0), SIZES
    yield SEED, CHECK, (0.5, 0.75), SIZES
    for seed in CONFIRM + STABILITY:
        sizes = SIZES if seed in CONFIRM else (1024,)
        yield seed, ("Ours", "Tie-Adjacent"), (0.5, 0.75), sizes


def pairs():
    q.selection.verify_lock()
    cal, d = q.selection.calibration("copilot")
    assert len(cal) == 1024
    for seed, names, scales, sizes in grids():
        for x in scales:
            for n in sizes:
                ref = read(n, x, "Ours", seed)
                cap = round(e.cpu.calibrated_capacity(cal, n) * x)
                for name in names:
                    row = read(n, x, name, seed)
                    assert int(row["capacity"]) == cap and int(row["delta"]) == d
                    if seed is None and n == 128 and x == 0.5:
                        py = read(n, x, name, impl="python")
                        assert all(
                            row[k] == py[k] for k in row if k not in TIMING | {"impl"}
                        )
                    same = ref["plan_digest"] == row["plan_digest"]
                    if same:
                        assert all(
                            row[k] == ref[k]
                            for k in ref
                            if k not in TIMING | {"method"}
                        )
                    yield dict(
                        seed=seed if seed is not None else "original",
                        **{k: v for k, v in row.items() if k != "seed"},
                        same_decisions=int(same),
                        reference_us=ref["J_us"],
                        saved_us=int(ref["J_us"]) - int(row["J_us"]),
                        p99_change_us=int(row["p99_us"]) - int(ref["p99_us"]),
                        extra_reads=int(row["read_pages"]) - int(ref["read_pages"]),
                    )


def summary(rows):
    for x in (0.5, 0.75):
        for n in SIZES:
            group = [
                r
                for r in rows
                if r["seed"] in CONFIRM
                and r["method"] == "Tie-Adjacent"
                and int(r["n"]) == n
                and float(r["cap_x"]) == x
            ]
            assert [r["seed"] for r in group] == list(CONFIRM)
            saved = [r["saved_us"] for r in group]
            yield dict(
                n=n,
                cap_x=x,
                **{f"saved_us_{s}": v for s, v in zip(CONFIRM, saved)},
                wins=sum(v > 0 for v in saved),
                ties=saved.count(0),
                losses=sum(v < 0 for v in saved),
                total_saved_us=sum(saved),
                omit_best_us=sum(saved) - max(saved),
                reference_us=sum(int(r["reference_us"]) for r in group),
                worst_p99_delta_us=max(r["p99_change_us"] for r in group),
                max_plan_p95_us=max(float(r["plan_p95_us"]) for r in group),
            )


def stability(rows):
    for x in (0.5, 0.75):
        group = [
            r
            for r in rows
            if r["seed"] in STABILITY
            and r["method"] == "Tie-Adjacent"
            and float(r["cap_x"]) == x
        ]
        assert [r["seed"] for r in group] == list(STABILITY)
        assert all(int(r["n"]) == 1024 for r in group)
        saved = [r["saved_us"] for r in group]
        change = [r["p99_change_us"] for r in group]
        yield dict(
            n=1024,
            cap_x=x,
            orders=len(group),
            wins=sum(v > 0 for v in saved),
            ties=saved.count(0),
            losses=sum(v < 0 for v in saved),
            total_saved_us=sum(saved),
            reference_us=sum(int(r["reference_us"]) for r in group),
            median_saved_us=median(saved),
            min_saved_us=min(saved),
            max_saved_us=max(saved),
            omit_best_us=sum(saved) - max(saved),
            median_p99_delta_us=median(change),
            worst_p99_delta_us=max(change),
            max_plan_p95_us=max(float(r["plan_p95_us"]) for r in group),
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use standard Python without -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--replay", action="store_true", help="recompute all rows before verification"
    )
    if ap.parse_args().replay:
        from high_replay import single

        for seed, names, scales, sizes in grids():
            for x in scales:
                for n in sizes:
                    for name in names:
                        single(n, x, name, seed=seed)
        for name in NAMES:
            single(128, 0.5, name, native=False)
    rows = list(pairs())
    write("high_pairs.csv", rows)
    write("high_confirm.csv", list(summary(rows)))
    write("high_stability.csv", list(stability(rows)))
    print(f"Verified {len(rows)} native replays and {len(NAMES)} pure Python controls")
    for r in rows:
        if r["method"] in CHECK[1:] and float(r["cap_x"]) < 1:
            print(
                r["seed"],
                r["n"],
                r["cap_x"],
                r["method"],
                r["saved_us"],
                r["p99_change_us"],
            )
