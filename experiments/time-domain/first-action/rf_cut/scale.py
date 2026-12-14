"""Prespecified 256-session Copilot extension of P1 whole, unchanged methods.

Use all seven resource points and all four non-overlapping blocks of each
test pack. Only the first block overlaps the prior 128-session prefix.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import sys

# Spawned workers inherit other experiment roots containing an evaluate.py.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import FROZEN, HERE, NAME, PLUGIN, e, grid, measure, w  # noqa: E402

METHODS = (
    NAME,
    "RF@auto",
    "Ours",
    w.ONE,
    "MDD-Base",
    "TripleKV-Oracle",
    "CacheWise",
    "A",
)
BLOCKS = (0, 256, 512, 768)


def design():
    seen = set()
    for c, path, _ in grid.holdout("all"):
        if c["panel"] != "P1d" or c["dataset"] != "Copilot":
            continue
        doc, packs = e.dataset(path, c["data_sha256"])
        anchor = e.cpu.calibrated_capacity(packs["cal"], 256)
        if c["delta"] != round(doc["baseline_page_us"] / c["speed_x"]):
            raise ValueError("different bandwidth")
        if len(packs[c["pack"]]) != 1024:
            raise ValueError("incomplete pack")
        for offset in BLOCKS:
            key = (c["pack"], offset, c["cap_x"], c["speed_x"])
            if key in seen:
                raise ValueError("repeated condition")
            seen.add(key)
            case = dict(
                c,
                panel="whole-256",
                n=256,
                offset=offset,
                capacity=round(c["cap_x"] * anchor),
            )
            yield case, path
    if len(seen) != 84:
        raise ValueError("unexpected extension size")


def run(task):
    c, path = task
    _, packs = e.dataset(path, c["data_sha256"])
    seq = packs[c["pack"]][c["offset"] : c["offset"] + 256]
    rows = []
    for method in METHODS:
        r = measure(seq, c) if method == NAME else w.measure(seq, c, method)
        if r["partial_reads"] or r["recoveries"] != 1536:
            raise ValueError("incomplete whole read")
        rows.append(
            dict(
                **c,
                method=method,
                **{k: r[k] for k in (*w.METRICS, "starts", "partial_reads")},
                rolling_competing=r.get("rolling_competing", ""),
                competing=r["competing"] if method == NAME else "",
            )
        )
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--jobs", type=int, default=3)
    args = cli.parse_args()
    grid.select_main.verify_lock()
    if e.sha(PLUGIN) != FROZEN:
        raise ValueError("different RF-Cut")
    files = [Path(__file__), HERE / "evaluate.py"]
    code = (
        w.sources() | e.sources(NAME, PLUGIN) | {e.relative(p): e.sha(p) for p in files}
    )
    tasks = list(design())
    info = dict(code=code, methods=list(METHODS), cases=[c for c, p in tasks], batch=0)
    folder = HERE / e.digest(info)[:12] / "results"
    folder.mkdir(exist_ok=True, parents=True)
    print(folder, flush=True)
    dest = folder / "scale.csv"
    stamp = folder / "manifest.json"
    if stamp.exists():
        if grid.matrix.read(stamp) != dict(info, files={dest.name: e.sha(dest)}):
            raise ValueError("changed report")
        print("verified")
    else:
        rows = []
        with ProcessPoolExecutor(args.jobs) as pool:
            for i, block in enumerate(pool.map(run, tasks), 1):
                rows.extend(block)
                if i % 7 == 0:
                    print(i, "/", len(tasks), flush=True)
        if any(e.sha(e.ROOT / p) != h for p, h in code.items()):
            raise ValueError("source changed")
        grid.bench.write_csv(dest, rows)
        grid.matrix.dump(stamp, dict(info, files={dest.name: e.sha(dest)}))
