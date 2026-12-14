"""Incremental calibration of Rank-Frontier after the first two candidates."""

from concurrent.futures import ProcessPoolExecutor

from compare_cal import HERE, OFFSETS, OUT, SIZES, fingerprint, lab, trial


def main():
    name = "Rank-Frontier"
    paths = lab.candidates()
    src = lab.e.sources(name, paths[name])
    key = lab.e.digest([fingerprint(), src, lab.e.sha(HERE / "frontier_cal.py")])
    cases = [
        (name, n, offset, history)
        for n in reversed(SIZES)
        for offset in OFFSETS
        for history in (False, True)
    ]
    with ProcessPoolExecutor(2) as pool:
        rows = []
        for row in pool.map(trial, cases):
            print(row["n"], row["offset"], row["signal"], row["J_us"], flush=True)
            rows.append(dict(source=key, **row))
    if key != lab.e.digest(
        [
            fingerprint(),
            lab.e.sources(name, paths[name]),
            lab.e.sha(HERE / "frontier_cal.py"),
        ]
    ):
        raise ValueError("calibration input changed")
    OUT.mkdir(exist_ok=True)
    lab.bench.write_csv(OUT / "frontier_cal.csv", rows)


if __name__ == "__main__":
    main()
