"""Rerun the four 128-session controls in reverse order, keeping both sets."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from p3b_scale import report, scale  # noqa: E402

REVERSE = HERE / "runs" / "reverse"
CONTROLS = ("TripleKV-Oracle", "A", "MDD-Base", "Ours")


def verify_repeat():
    groups: dict[str, dict] = {"original": {}, "reverse": {}}
    for path in sorted((REVERSE / "runs").glob("test1_128_*/attempt-*/status.json")):
        status = json.loads(path.read_text(encoding="utf-8"))
        if status["status"] != "finished":
            continue
        name = status["row"]["policy"]
        report.verify(name in CONTROLS and name not in groups["reverse"], name)
        ref = HERE / "runs" / path.parents[1].name
        report.verify((ref / "design.json").read_bytes() == (path.parents[1] / "design.json").read_bytes(),
                      "Repeat design differs from original")
        base, = [f for f in ref.glob("attempt-*/status.json") if json.loads(f.read_text())["status"] == "finished"]
        groups["original"][name] = report.inspect(base)
        groups["reverse"][name] = report.inspect(path)
    for group in groups.values():
        report.verify(set(group) == set(CONTROLS), "Incomplete repeat")
        for name, (stats, _) in group.items():
            report.verify(stats["initial"] == "ready" and stats["dispatch"] == "overlap-v1"
                          and stats["p1_status"] == ("native" if name == "A" else "verified"), name)
            report.verify(stats["warm_sha256"] == groups["original"][name][0]["warm_sha256"],
                          "Different warm state across repeats")
    repeat = groups["reverse"]
    report.output("reverse_controls.csv", [repeat[name][0] for name in CONTROLS])
    # These are the original candidate waves. Only the four controls were repeated.
    key = repeat["Ours"][0]["design_key"]
    for path in sorted((HERE / "runs").glob(f"test1_128_{key}_*/attempt-*/status.json")):
        status = json.loads(path.read_text(encoding="utf-8"))
        if status["status"] != "finished" or status["row"]["policy"] in CONTROLS:
            continue
        name = status["row"]["policy"]
        report.verify(name not in repeat, name)
        repeat[name] = report.inspect(path)
    pairs, candidates = report.comparisons(repeat)
    for row in pairs + candidates:
        report.verify(all(v for k, v in row.items() if k.startswith("same_")), "Unmatched pair")
    report.output("reverse_pairs.csv", pairs)
    if candidates:
        report.output("reverse_candidates.csv", candidates)
    for label, group in groups.items():
        row = report.compare(group["Ours"], group["MDD-Base"])
        print(label, row["sum_return_first_us_gain_pct"], row["sum_return_end_us_gain_pct"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Launch all four GPU engines sequentially")
    if parser.parse_args().run:
        # Only the run and input directories change. The real driver hashes its own source.
        scale.freeze(REVERSE / "triple.py", (HERE / "triple.py").read_bytes())
        args = ["scale.py", "--sizes", "128", "--policies", *CONTROLS]
        with patch.object(scale, "HERE", REVERSE), patch.object(sys, "argv", args):
            scale.main()
    verify_repeat()
