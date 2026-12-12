"""Hold the P3a physical geometry constant and vary only the time divisor."""
import argparse
import csv
import gzip
import io
import json
from statistics import median

from high import DATA, HERE, LEVELS, POLICIES, SCALE, Turn, metrics, simulate, snapshot
from verify import audit

OUT = HERE / "results/e77b0d9308ae"


def sweep():
    audit(OUT)
    cfg = json.loads((OUT / "manifest.json").read_text())
    ids, original, sizes, caps = snapshot()
    with gzip.open(DATA, "rt") as stream:
        sessions = json.load(stream)["sets"][cfg["pack"]][:max(LEVELS)]
    assert [s["session_id"] for s in sessions] == ids
    with (HERE / "clocks.csv").open() as stream:
        reference = {(int(r["n"]), r["policy"]): int(r["J_us"]) for r in csv.DictReader(stream)
                     if r["source"] == "anchor"}
    rows = []
    for div in (1, 2, 4, 8, 16, 32, 64, 128):
        traces = []
        for count, session in zip(sizes, sessions):
            t = session["records"][cfg["transition"] - 1]
            times = [max(1, round(t[k]/div)) for k in ("gap_us", "u_hat_us", "use_us")]
            traces.append([Turn(count, *times)])
        if div == SCALE:
            assert traces == original
        for n in LEVELS:
            row = dict(n=n, divisor=div, capacity=caps[n], median_gap_us=median(t[0].gap for t in traces[:n]),
                       missing_service_us=(sum(sizes[:n])-caps[n])*cfg["calibration"])
            costs = {}
            for p in POLICIES:
                result = simulate(traces[:n], caps[n], cfg["calibration"], p, batch=cfg["batch"],
                                  mode="soft", profile="paired", actions=True, trace_plans=True)
                metrics(result, n, caps[n])
                if p == "MDD-Base":
                    plan = next(e for e in result["events"] if e["event"] == "plan")
                    jobs = plan["jobs"]
                    missing = [jobs[i][0]-jobs[i][1] for i in plan["order"] if jobs[i][0] > jobs[i][1]]
                    assert sum(missing)*cfg["calibration"] == row["missing_service_us"]
                    row["missing_jobs"] = len(missing)
                    row["mdd_nondecreasing_missing"] = missing == sorted(missing)
                costs[p] = result["J_us"]
                row[p + "_J_us"] = result["J_us"]
                row[p + "_read_pages"] = result["read_pages"]
                if div == SCALE:
                    assert costs[p] == reference[n, p]
            gain = 100*(1-costs["Ours"]/costs["MDD-Base"]) if costs["MDD-Base"] else None
            row["gain_vs_MDD_pct"] = round(gain, 6) if gain is not None else None
            rows.append(row)
    assert len(rows) == 32
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    verify_only = parser.parse_args().verify
    data = sweep()
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    dest = HERE / "time_scale.csv"
    if verify_only or dest.exists():
        assert dest.read_text() == output.getvalue()
    else:
        dest.write_text(output.getvalue(), newline="\n")
    for n in LEVELS:
        print(n, [(r["gain_vs_MDD_pct"], r["mdd_nondecreasing_missing"]) for r in data if r["n"] == n])
