"""Compare matched cumulative recovery times in a completed local GPU report."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

from .metrics import require
from unified.policies.registry import P1
from unified.executor.reclamation import protocol
from unified.protocols.baseline import engine
from unified.protocols.chain import HOST_PAGES, TURNS
from unified.protocols.copilot import PACKS, SIZES


def totals(trials):
    keys = ["ready_us", "stable_ready_us", "admission_us", "first_us", "read_pages",
            "reread_pages", "timely_pages"]
    if trials[0].get("tier"):
        keys.append("dynamic_timely_pages")
    values = {k: sum(int(r[k]) for r in trials) for k in keys}
    values["ttft_us"] = values.pop("first_us")
    values["queue_us"] = values["admission_us"] - values["stable_ready_us"]
    return values


def compare(rows, runs, policies=tuple(P1), *, first_pass=False):
    require("Ours" in policies, "expected the original Ours")
    modes = {r.get("reclaim") for r in runs.values()}
    require(len(modes) == 1, "mixed or missing execution protocols")
    mode = modes.pop()
    method = "Ours"
    groups: dict = defaultdict(dict)
    controls: dict = {}
    seen = set()
    for r in rows:
        if r["cohort"] != "all":
            continue
        key, ref = r["run"], runs.get(r["run"])
        require(ref and key not in seen and r["backend"] == "sglang", "unknown or repeated trial")
        seen.add(key)
        for k in ("backend", "pack", "size", "tier", "policy", "repeat",
                  "reclaim", "effective_reclaim", "respect_order"):
            require(str(r.get(k)) == str(ref.get(k)), "mismatched manifest: " + k)
        if mode is not None:
            require((ref["effective_reclaim"], ref["respect_order"]) == protocol(ref["policy"], mode),
                    "unexpected policy override")
        condition = (r["pack"], int(r["size"]), r.get("tier", ""))
        control = tuple(ref[k] for k in ("input", "warm", "outputs"))
        require(all(control) and controls.setdefault(condition, control) == control, "unmatched controls")
        require(int(r["n"]) == condition[1] * (TURNS if condition[2] else 1), "missing recoveries")
        require(0 <= int(r["ready_us"]) <= int(r["stable_ready_us"]) <= int(r["admission_us"])
                <= int(r["first_us"]) and int(r["first_us"]) > 0, "invalid timing")
        slot = r["policy"], int(r["repeat"])
        require(slot not in groups[condition], "duplicate policy and repeat")
        groups[condition][slot] = r
    require(seen and seen == runs.keys(), "missing trials")
    result = []
    repeats = range(1 if first_pass else 3)
    for (pack, size, tier), group in sorted(groups.items()):
        require(group.keys() == {(p, i) for p in policies for i in repeats}, "unbalanced policies or repeats")
        ours = [group[method, i] for i in repeats]
        a = totals(ours)
        for name in policies:
            if name == method:
                continue
            baseline = [group[name, i] for i in repeats]
            b = totals(baseline)
            wins = sum(int(x["first_us"]) < int(y["first_us"]) for x, y in zip(ours, baseline, strict=True))
            pair = dict(pack=pack, size=size, tier=tier, reclaim=mode, method=method, baseline=name, pairs=len(ours),
                        recoveries=sum(int(r["n"]) for r in ours), ours_wins=wins,
                        ours_gain_pct=round(100 * (1 - a["ttft_us"] / b["ttft_us"]), 4))
            for side, values in (("ours", a), ("base", b)):
                pair.update({f"{side}_{k}": v for k, v in values.items()})
            result.append(pair)
    return result


def report(folder, *, first_pass=False):
    manifest = json.loads((folder / "manifest.json").read_text())
    table = folder / "summary.csv"
    require(engine.sha(table) == manifest["summary"], "modified summary")
    with table.open(newline="") as stream:
        names = {r["policy"] for r in manifest["runs"].values()}
        require(names == set(P1), "expected the five frozen policies")
        pairs = compare(csv.DictReader(stream), manifest["runs"], sorted(names), first_pass=first_pass)
    chain = bool(pairs[0]["tier"])
    packs = PACKS[:2] if chain else PACKS
    tiers = tuple(HOST_PAGES) if chain else ("",)
    if first_pass:
        packs, tiers = packs[:1], tiers[:1]
    expected = {(p, n, t) for p in packs for n in SIZES for t in tiers}
    require({(r["pack"], r["size"], r["tier"]) for r in pairs} == expected, "incomplete local matrix")
    with (folder / "paired.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--first-pass", action="store_true", help="check only the 15 first-pass runs")
    args = parser.parse_args()
    report(args.folder, first_pass=args.first_pass)
