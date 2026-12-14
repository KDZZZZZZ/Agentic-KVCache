"""Rebuild the selection inventory from sealed records, without running planners."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
from statistics import median
import sys

OUT = Path(__file__).resolve().parent
LAB = OUT.parent
ROOT = LAB.parents[1]
sys.path.insert(0, str(LAB))
import quick_eval as screen  # noqa: E402


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def rel(path):
    return path.relative_to(ROOT).as_posix()


def ordered_index():
    # Same table format as check_algorithm_index. Only the last cell scores fresh900.
    guide = screen.index.GUIDE.read_text(encoding="utf8")
    result = {}
    for name, tail in re.findall(r"^\| `([^`]+)` \| (.+)\|$", guide, re.M):
        score = tail.split("|")[-1].strip()
        if re.fullmatch(r"\d+ / \d+", score):
            check(name not in result, f"ambiguous fresh score {name}")
            result[name] = tuple(map(int, score.split("/")))
    return result


def case(r):
    return r["data"], int(r["n"]), float(r["cap_x"])


def compare(costs, ref):
    check(costs.keys() == ref.keys() and len(costs) == 18, "unmatched calibration cases")
    gaps = [ref[k] - v for k, v in costs.items()]
    return (round(100 * sum(gaps) / sum(ref.values()), 6), sum(x > 0 for x in gaps),
            gaps.count(0), sum(x < 0 for x in gaps), max(0, -min(gaps)) / 1e6)


def inventory():
    guide = ordered_index()
    registry = set(screen.index.methods.NAMES) | set(screen.index.plugins())
    candidates = screen.candidates()
    lock = screen.selection.verify_lock()
    environment = json.loads((LAB / "selection/protocol.json").read_bytes())
    controls: dict[str, dict] = defaultdict(dict)
    for r in read(LAB / "selection/calibration.csv"):
        bucket = controls[r["method"]]
        check(case(r) not in bucket, "duplicate lock case")
        bucket[case(r)] = int(r["J_us"])
    check(screen.e.sha(screen.validation.INPUT) == screen.validation.FRESH_SHA256, "fresh900 changed")
    opt = [int(r["OPT"]) for r in read(screen.validation.INPUT)]
    check(len(opt) == 900 and sum(opt) == 147552, "fresh900 universe changed")
    rows = []
    for name in sorted(registry | guide.keys()):
        hits, total = guide.get(name, (None, None))
        costs = controls.get(name)
        plan = lock["median_ms"].get(name)
        source = "ALGORITHMS.md"
        kind = ("历史构造" if name not in registry else "外部基线" if name in screen.e.EXTERNAL
                else "正式主算法" if name == "Ours" else "插件" if candidates[name] else "内置")
        status = "仅静态" if hits is not None else "不适用"
        if costs:
            source = rel(LAB / "selection/calibration.csv")
            status = "选型校准"
        elif plan is not None:
            status = "静态与计时"
            source = rel(LAB / "selection/timing.csv")
        pages = rec_id = mismatch = delay = None
        if name in candidates:
            # The archived runs share the selection machine, even when the reader runs elsewhere.
            spec = dict(screen.spec_for(name, candidates[name]), cpu=environment["cpu"], python=environment["python"])
            folder, recorded = screen.record_for(spec)
            if folder.is_dir():
                summary = screen.verified(folder, recorded)
                static = summary["static"]
                rec_id = folder.name
                status = "初筛" if spec == recorded else "初筛兼容档"
                source = rel(folder / "manifest.json")
                raw = read(folder / "fresh.csv")
                check([int(r["case"]) for r in raw] == list(range(900))
                      and [int(r["OPT"]) for r in raw] == opt
                      and all(r["method"] == name and int(r["F"]) - int(r["OPT"]) == int(r["gap"]) >= 0
                              for r in raw), f"static inputs changed for {name}")
                observed = sum(int(r["gap"]) == 0 for r in raw), sum(int(r["F"]) for r in raw)
                check(observed == (hits, total) == (static["hits"], static["total_F"]), f"score drift {name}")
                mismatch, delay = static["keep_mismatch"], static["delay_nonzero"]
                timing = read(folder / "timing.csv")
                plan = median(float(r["ms"]) for r in timing)
                check(len(timing) == 3 and plan == static["median_ms"]
                      and all((r["method"], r["data"], r["n"], r["turn"], r["cap_x"]) ==
                              (name, "copilot", "128", "6", "0.5") for r in timing), f"timing drift {name}")
                closed = read(folder / "closed.csv")
                check(len(closed) == 18 and all(
                    int(r["recoveries"]) == int(r["n"]) * 6 and
                    all(int(r[c]) == controls[c][case(r)] for c in screen.CONTROLS)
                    for r in closed), f"calibration changed for {name}")
                actual = {case(r): int(r["J_us"]) for r in closed}
                check(not costs or costs == actual, f"calibration lock differs for {name}")
                costs = actual
                pages = sum(int(r["read_pages"]) for r in closed)
        row = dict(method=name, kind=kind, status=status, fresh_hits=hits, fresh_n=900 if hits is not None else None,
                   total_F=total, cal_n=len(costs) if costs else None, cal_wait_s=sum(costs.values()) / 1e6 if costs else None)
        worst = None
        for control, key in (("Ours", "ours"), ("MDD-Base", "mdd")):
            gain, wins, ties, losses, extra = compare(costs, controls[control]) if costs else (None,) * 5
            row.update({f"gain_{key}_pct": gain, f"wins_{key}": wins, f"ties_{key}": ties, f"losses_{key}": losses})
            if key == "ours":
                worst = extra
        row.update(worst_extra_ours_s=worst, plan_128_ms=plan, read_pages=pages, source=source,
                   lock_plan_128_ms=lock["median_ms"].get(name), record_id=rec_id,
                   keep_mismatch=mismatch, delay_nonzero=delay,
                   ordered_gap_pct=round(100 * (total / sum(opt) - 1), 6) if total is not None else None)
        rows.append(row)
    return rows


def retention():
    folder = LAB / "mechanisms/97c5529674c5"
    lock = json.loads((folder / "manifest.json").read_bytes())
    check(all(screen.e.sha(folder / f) == h for f, h in lock["files"].items()) and
          all(screen.e.sha(ROOT / p) == h for p, h in lock["sources"].items()), "P2a fingerprint changed")
    source = folder / "retention.csv"
    rows = read(source)
    keys = {(r["dataset"], r["pack"], r["n"], r["cap_x"], r["speed_x"], r["turn"]) for r in rows}
    check(len(rows) == len(keys) == 1944, "missing or repeated P2a state")
    # This archive calls ordered F 'J_us'. Neither column is a closed-loop score.
    subject = sum(int(r["exact_J_us"]) for r in rows)
    control = sum(int(r["control_J_us"]) for r in rows)
    gaps = [int(r["control_J_us"]) - int(r["exact_J_us"]) for r in rows]
    return dict(panel="P2a 同序驻留", metric="ordered_J_us", subject="MDD 序精确驻留", control="MDD 序 LRU 裁尾",
                conditions=len(rows), wins=sum(v > 0 for v in gaps), ties=gaps.count(0), losses=sum(v < 0 for v in gaps),
                subject_s=subject / 1e6, control_s=control / 1e6,
                gain_pct=round(100 * (1 - subject / control), 6), source=rel(source))


def mechanisms():
    panels = (("同状态", "rank-same-state/57f644ac2f39", 1560),
              ("P2b 选序", "rank-matched/d09404487ab6", 260),
              ("P2b 执行", "formal-execution/088ff87417ea", 260))
    rows = [retention()]
    for label, key, n in panels:
        folder = LAB / "results" / key
        lock = json.loads((folder / "manifest.json").read_bytes())
        check(lock["id"][:12] == folder.name and
              all(screen.e.sha(folder / f) == h for f, h in lock["files"].items()) and
              all(screen.e.sha(ROOT / p) == h for paths in lock["sources"].values() for p, h in paths.items()),
              f"mechanism fingerprint changed {key}")
        runs: dict[str, dict] = defaultdict(dict)
        metric = lock["metric"]
        for r in read(folder / "runs.csv"):
            cases = runs[r["method"]]
            check(r["condition"] not in cases, "duplicate condition")
            cases[r["condition"]] = int(r[metric])
        source = folder / "summary.csv"
        for r in read(source):
            if r["dataset"] != "ALL" or r["subject"] != "Ours":
                continue
            subject, ref = runs["Ours"], runs[r["control"]]
            check(len(subject) == n == int(r["conditions"]) and subject.keys() == ref.keys()
                  and r["metric"] == metric, "unmatched P2")
            gaps = [ref[k] - v for k, v in subject.items()]
            wtl = sum(x > 0 for x in gaps), gaps.count(0), sum(x < 0 for x in gaps)
            gain = round(100 * sum(gaps) / sum(ref.values()), 6)
            check(wtl == tuple(int(r[k]) for k in ("wins", "ties", "losses"))
                  and sum(subject.values()) == int(r["subject_total_us"])
                  and sum(ref.values()) == int(r["control_total_us"])
                  and gain == float(r["reduction_pct"]), f"invalid comparison {r['control']}")
            rows.append(dict(panel=label, metric=metric, subject="Ours", control=r["control"],
                             conditions=n, wins=wtl[0], ties=wtl[1], losses=wtl[2],
                             subject_s=sum(subject.values())/1e6, control_s=sum(ref.values())/1e6,
                             gain_pct=gain, source=rel(source)))
    return rows


if __name__ == "__main__":
    table, panels = inventory(), mechanisms()
    write("screening.csv", table)
    write("mechanisms.csv", panels)
    print(len(table), "methods,", sum(bool(r["cal_n"]) for r in table), "calibrated,", len(panels), "P2 pairs")
