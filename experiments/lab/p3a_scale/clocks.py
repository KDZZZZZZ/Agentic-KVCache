"""Shared service clocks with zero planner time. No HiCache or GPU required."""
import argparse
import csv
import gzip
import io
import json
import sys
from pathlib import Path

from high import EXP, HERE, LEVELS, POLICIES, checksum, metrics, simulate, snapshot
from verify import audit

# diagnose imports the frozen v1 solver by default. Load the actual P3a solver first.
sys.path.insert(0, str(EXP / "redesign/cpu"))
import scheduling_variants  # noqa: E402
import prefix_solver  # noqa: E402
from diagnose import TapeDriver  # noqa: E402

OUT = HERE / "results/e77b0d9308ae"


def compare():
    audit(OUT)
    assert Path(prefix_solver.__file__).resolve() == EXP / "prefix-study/prefix_solver.py"
    assert scheduling_variants.solve_with_prefixes is prefix_solver.solve_with_prefixes
    cfg = json.loads((OUT / "manifest.json").read_text())
    _, traces, _, caps = snapshot()
    anchor = cfg["calibration"]
    rows = []
    for n in LEVELS:
        clocks: list[tuple[str, int, list[dict]]] = [("anchor", -1, [])]
        for source in POLICIES:
            for rep in range(3):
                with gzip.open(OUT / f"{n}-{rep}-{source}.json.gz", "rt") as stream:
                    clocks.append((source, rep, json.load(stream)["delivery"]))
        for source, rep, batches in clocks:
            for policy in POLICIES:
                driver = TapeDriver(batches, anchor)
                args = dict(traces=traces[:n], capacity=caps[n], delta=anchor, policy=policy,
                            batch=cfg["batch"], mode="soft", profile="paired")
                r = simulate(**args, actions=True, trace_plans=True, driver=driver)
                metrics(r, n, caps[n])
                assert r["read_pages"] == driver.cursor
                if not batches:
                    des = simulate(**args)
                    assert all(r[k] == des[k] for k in ("J_us", "read_pages", "replans", "evicted_pages"))
                rows.append(dict(n=n, source=source, repeat=rep, policy=policy, J_us=r["J_us"],
                                 read_pages=driver.cursor, replans=r["replans"],
                                 padded_pages=max(0, driver.cursor - len(driver.tape)) if batches else 0))
    assert len(rows) == 120
    return rows


def report(rows):
    for n in LEVELS:
        case = [r for r in rows if r["n"] == n]
        costs = {p: [r["J_us"] for r in case if r["policy"] == p] for p in POLICIES}
        changes = [100*(1-x/y) for x, y in zip(costs["Ours"], costs["MDD-Base"])]
        tape = changes[1:]
        print(n, "anchor J (s)", *(xs[0]/1e6 for xs in costs.values()), "gain (%)", round(changes[0], 3),
              "shared gains min/max (%)", round(min(tape), 3), round(max(tape), 3),
              "wins/ties/losses", sum(x > 0 for x in tape), tape.count(0), sum(x < 0 for x in tape),
              "padded pages", sum(r["padded_pages"] for r in case), "max", max(r["padded_pages"] for r in case))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    verify_only = parser.parse_args().verify
    results = compare()
    report(results)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
    files = [Path(__file__), HERE / "verify.py", EXP / "redesign/resource/diagnose.py",
             OUT / "manifest.json", OUT / "summary.csv", *sorted(OUT.glob("*.json.gz"))]
    hashes = json.dumps({p.name: checksum(p) for p in files}, indent=2) + "\n"
    for filename, content in (("clocks.csv", buffer.getvalue()), ("clocks.json", hashes)):
        path = HERE / filename
        if verify_only or path.exists():
            assert path.read_text() == content, filename
        else:
            path.write_text(content, newline="\n")
