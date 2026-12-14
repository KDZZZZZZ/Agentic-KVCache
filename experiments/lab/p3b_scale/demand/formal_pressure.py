"""Paired six-round controls from the immutable P1c and P1d results."""
from collections import defaultdict
import csv
from pathlib import Path

LAB = Path(__file__).resolve().parents[2]
SOURCES = ("formal-p1c/2fa7a8bc7045", "formal-p1d/804bd6a46927")
SCALES = [(n, cap, 1.) for cap in (.5, 1.) for n in (16, 32, 64, 128)]
BANDWIDTH = [(128, .75, b) for b in (.5, 1., 2.)]


def collect():
    groups: dict[tuple, dict] = defaultdict(lambda: defaultdict(dict))
    for source in SOURCES:
        with (LAB / "results" / source / "runs.csv").open(encoding="utf8") as stream:
            for r in csv.DictReader(stream):
                key = (int(r["n"]), float(r["cap_x"]), float(r["speed_x"]))
                method = r["method"]
                if key not in SCALES + BANDWIDTH or method not in ("Ours", "MDD-Base"):
                    continue
                pair = groups[key][r["dataset"], r["data_sha256"], r["pack"]]
                if (method in pair or r["mode"] != "paired-soft" or int(r["recoveries"]) != 6 * key[0]
                        or r["batch"] != "16" or r["calibration"] not in {"direct", "scaled"}):
                    raise ValueError("Unexpected P1 method or coverage")
                pair[method] = r
    base = groups[SCALES[0]]
    for n, cap, speed in SCALES + BANDWIDTH:
        group = groups[n, cap, speed]
        if len(group) != 9 or group.keys() != base.keys():
            raise ValueError("Different P1 packs")
        left, right = [], []
        for pack, pair in group.items():
            a, b = pair["Ours"], pair["MDD-Base"]
            standard = groups[n, cap, 1.][pack]["Ours"]
            if (a["condition"] != b["condition"] or a["capacity"] != b["capacity"]
                    or a["calibration"] != b["calibration"] or a["calibration"] != standard["calibration"]
                    or a["capacity"] != standard["capacity"] or a["delta"] != b["delta"]
                    or int(a["delta"]) * speed != int(base[pack]["Ours"]["delta"])):
                raise ValueError("Unmatched P1 resource setting")
            left.append(int(a["J_us"]))
            right.append(int(b["J_us"]))
        wins = sum(a < b for a, b in zip(left, right, strict=True))
        ties = sum(a == b for a, b in zip(left, right, strict=True))
        scaled = sum(p["Ours"]["calibration"] == "scaled" for p in group.values())
        yield dict(n=n, cap_x=cap, speed_x=speed, packs=len(group), scaled=scaled, ours_s=sum(left) / 1e6,
                   mdd_s=sum(right) / 1e6, saved_s=(sum(right) - sum(left)) / 1e6,
                   saved_pct=100 * (1 - sum(left) / sum(right)), win=wins, tie=ties, loss=len(group) - wins - ties)


if __name__ == "__main__":
    results = list(collect())
    with (LAB / "p3b_scale/flight/formal_pressure.csv").open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
