"""Assemble the offline algorithm comparison from scored, protocol-specific tables."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIZES = (64, 128, 256, 512, 1024)
LEAD = ("Rank-Frontier", "Ours", "RF-Cut", "Dynasearch-1T", "Relocate-1",
        "MDD-Exact", "MDD-Base", "Rank-Now", "Rank-Reserve", "Chain-Read")
TEXT = {"stage", "method", "panel", "scenario", "dataset", "kind", "record_id", "control", "subject"}


def read(name):
    def cell(key, value):
        if not value:
            return None
        if key in TEXT:
            return value
        try:
            return int(value) if value.isdecimal() else float(value)
        except ValueError:
            return value
    with (HERE / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        return [{k: cell(k, v) for k, v in row.items()} for row in csv.DictReader(f)]


def lookup(rows, **match):
    filtered = [r for r in rows if all(r[k] == v for k, v in match.items())]
    by_name = {r["method"]: r for r in filtered}
    if len(by_name) != len(filtered):
        raise ValueError(f"ambiguous selection: {match}")
    return by_name


def overview(data):
    screen = lookup(data["screening"])
    rows = data["p1"] + data["whole"] + data["p3a"] + data["p3b"]
    names = set(screen) | {r["method"] for r in rows}
    if set(LEAD) - names:
        raise ValueError("unknown lead candidate")
    panels = {
        "p1": lookup(data["p1"], panel="P1a-d"),
        "p1d": lookup(data["p1"], panel="P1d"),
        "robust": lookup(data["p1"], panel="P1e", scenario="return-100"),
        "whole": lookup(data["whole"], panel="P1a-d", dataset="ALL"),
        "whole256": lookup(data["whole"], panel="256", dataset="ALL"),
    }
    a = {n: lookup(data["p3a"], size=n) for n in SIZES}
    b = {n: lookup(data["p3b"], size=n) for n in SIZES}
    for n in SIZES:
        if a[n].keys() != b[n].keys():
            raise ValueError(f"incomplete P3 pairing at {n}")
    for name in [*LEAD, *sorted(names-set(LEAD))]:
        meta = screen.get(name, {})
        kind = meta.get("kind", "整读参数" if name.startswith("RF@") else "执行改版")
        row = dict(method=name, kind=kind, fresh_hits=meta.get("fresh_hits"),
                   cal_gain_mdd_pct=meta.get("gain_mdd_pct"), plan_128_ms=meta.get("plan_128_ms"))
        for panel, table in panels.items():
            # RF@16 is separately labeled in the whole-read experiment.
            record = table.get(name, {})
            row[panel + "_gain_mdd_pct"] = record.get("gain_mdd_pct")
            row[panel + "_s"] = record.get("wait_s", record.get("total_s"))
        row["p3_sizes"] = sum(name in b[n] for n in SIZES)
        for n in SIZES:
            row[f"a{n}_ready_s"] = a[n].get(name, {}).get("ready_s")
            for field in ("restore_ttft_s", "all_ttft_s", "gain_mdd_pct", "all_gain_mdd_pct",
                          "read_pages", "within_turn_rereads", "cross_turn_rereads", "mean_plan_ms"):
                row[f"b{n}_{field}"] = b[n].get(name, {}).get(field)
        yield row


def main():
    data = {name: read(name) for name in ("screening", "p1", "p1_source", "whole", "mechanisms", "p3a", "p3b")}
    methods = data["overview"] = list(overview(data))
    with (HERE / "overview.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=methods[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(methods)
    data["p1"].extend(data.pop("p1_source"))
    # Embed column names only once per table. No filesystem, CDN or network needed.
    packed = {}
    for name, rows in data.items():
        columns = list(rows[0])
        packed[name] = [columns, [[r[k] for k in columns] for r in rows]]
    payload = json.dumps(packed, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    template = (HERE / "view.html").read_text(encoding="utf8")
    (HERE / "index.html").write_text(template.replace("/* PAYLOAD */null", payload), encoding="utf8")
    print(len(methods), "entries,", {k: len(v) for k, v in data.items()})


if __name__ == "__main__":
    main()
