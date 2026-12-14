"""Audit a six-turn calibration screen against the frozen plans and actual GETs."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

from .admission import inspect
from .capacity import require, verify_protocol
from .lengths import inspect as by_length
from .reclaim_replay import replay
from unified.core.events import events
from unified.executor.reclamation import MODES, protocol
from unified.protocols.baseline import engine


def receipts(rows, counts):
    for e in rows:
        if e["kind"] == "capacity" and e["commit"] and e["feasible"]:
            counts["grants"] += 1
            if e["gap"]:
                counts["deficits"] += 1
                require(e["protected_gap"] == max(0, e["gap"] - e["unprotected"]), "excess trim")
        elif e["kind"] == "capacity_done":
            counts["receipts"] += 1
            require(e["reclaimed"] == e["gap"] == e["free_after"] - e["free"], "capacity mismatch")
        elif e["kind"] == "issue":
            counts["issued"] += 1
        yield e


def screen(root, modes=("lru",)):
    controls, result = set(), []
    for mode in modes:
        folder = root / mode
        report = folder / "report"
        manifest = json.loads((report / "manifest.json").read_text())
        require(engine.sha(report / "summary.csv") == manifest["summary"], "changed summary")
        names = set()
        for key, meta in manifest["runs"].items():
            path = folder / key / meta["attempt"]
            fp = json.loads((path / "finished.json").read_text())["fingerprint"]
            spec = fp["spec"]
            policy = spec["policy"]
            rule = protocol(policy, mode)
            require(policy == meta["policy"] and policy not in names and spec["reclaim"] == mode
                    and spec["respect_order"] == rule.respect_order, "wrong policy or protocol")
            names.add(policy)
            audit = json.loads((path / "audit.json").read_text())
            base = audit["cohorts"]["all"]
            data = inspect(path)
            require((data["pack"], data["size"], data["tier"], data["repeat"], data["n"],
                     data["max_running"], data["admission"]) == ("cal", 256, "tight", 0, 1536, 16, "ready"),
                    "wrong calibration condition")
            options = {k: v for k, v in spec.items() if k not in ("policy", "reclaim", "respect_order")}
            controls.add(engine.digest([dict(fp, spec=options), audit["outputs"], audit["warm"]]))
            counts: Counter = Counter()
            trace = verify_protocol(events(path / "events.jsonl.gz"), rule)
            stats = replay(receipts(trace, counts), observed=rule, window=None)[rule]
            require(counts["issued"] == stats["issued"] > 0 and counts["grants"] == counts["receipts"] > 0
                    and stats["trim_pages"] == base["demand_trimmed_pages"], "incomplete read audit")
            long, = [r for r in by_length(path) if r["pages"] == "16"]
            result.append(dict(reclaim=mode, respect_order=rule.respect_order, **data,
                               **{k: base[k] for k in ("peak_pending", "peak_missing", "read_pages",
                                                      "reread_pages", "all_timely_pages")},
                               **{k: counts[k] for k in ("grants", "receipts", "deficits", "issued")},
                               broken=stats["broken"], broken_16=stats["broken_16"],
                               n_16=long["n"], ready_16_us=long["ready_us"], first_16_us=long["first_us"],
                               decisions=audit["parity"], planning_ns=audit["planning_ns"]))
        require(names == {"MDD", "Ours"}, "expected one Ours/MDD pair")
    require(len(controls) == 1, "different inputs, environment, code, outputs or warm state")
    return sorted(result, key=lambda r: (modes.index(r["reclaim"]), r["policy"] != "Ours"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--modes", nargs="+", choices=MODES, default=["lru"])
    args = p.parse_args()
    rows = screen(args.root, args.modes)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
