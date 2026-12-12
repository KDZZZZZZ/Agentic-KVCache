"""M2, T1 and P2 mechanism tests on the frozen holdout splits. See mechanisms.md."""

import argparse
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from fractions import Fraction
from heapq import heappop, heappush
from itertools import permutations, product
from math import inf
from pathlib import Path
from unittest.mock import patch

import engine as e
import matrix
import fixed_order
import frontier
import page
import policies
import simulator

sys.path.insert(0, str(e.methods.EXP))
import motivation  # noqa: E402

OUT = e.LAB / "mechanisms"
DATA = e.LAB / "datasets" / "holdout"
SOURCES = ("copilot", "freeinference", "tracelab")
TIERS = (629 / 1030, 1.0, 1431 / 1030)
HIGH = [(c, 1.0) for c in (0.5, 0.75, 1.0, 1.25, 1.5)] + [(0.75, 0.5), (0.75, 2.0)]
CERT = "jointly_feasible_with_reads"


def prewarm(turns, capacity):
    hot = simulator.warm([t.pages for t in turns], capacity)
    return [(t.pages, h, t.gap, t.estimate) for t, h in zip(turns, hot)]


def classify(jobs, capacity, delta):
    order = sorted(range(len(jobs)), key=lambda i: jobs[i][2])
    cost = page.fixed(jobs, capacity, order, delta).cost
    label = motivation.classify(jobs, order, delta, cost == 0)
    assert (cost == 0) == (label in (CERT, "all_resident"))
    return dict(label=label, edd_F_us=cost, missing=sum(n > r for n, r, _, _ in jobs))


def boundary(jobs, capacity, delta):
    # Neither scan is allowed to change the initial hot vector.
    floor = frontier.capacity_floor(jobs)
    minimum = frontier.minimum_capacity(jobs, delta)
    maximum = frontier.maximum_page_time(jobs, capacity)
    if minimum is not None:
        assert frontier.feasible(jobs, minimum, delta)
        assert minimum == floor or not frontier.feasible(jobs, minimum - 1, delta)
        assert frontier.feasible(jobs, minimum + 1, delta)
    if maximum not in (None, inf):
        assert frontier.feasible(jobs, capacity, maximum)
        assert frontier.feasible(jobs, capacity, maximum * Fraction(99, 100))
        assert not frontier.feasible(jobs, capacity, maximum * Fraction(101, 100))
    assert (minimum is not None and minimum <= capacity) == (maximum is not None and maximum >= delta)
    return dict(floor=floor, min_capacity=minimum, max_page_us=str(maximum))


def ordered_slots(jobs, capacity, delta, order, keep):
    """Independent page reservations, including all possible initial trims."""
    release = [0] * (capacity - sum(keep))
    read = last = cost = 0
    for i in order:
        n, _, due, duration = jobs[i]
        if n - keep[i] > len(release):
            return inf
        for _ in range(n - keep[i]):
            read = max(read, heappop(release)) + delta
        last = max(last, read, due)
        cost += last - due
        for _ in range(n):
            heappush(release, last + duration)
    return cost


def independent(turns, delta, main):
    # Exactly one initially hot page per request, not the M2 warm state.
    jobs = [(t.pages, 1, t.gap, t.estimate) for t in turns]
    cap = max(len(jobs), max(t.pages for t in turns), round(0.65 * sum(t.pages for t in turns)))
    opt = inf
    for order in permutations(range(len(jobs))):
        best = min(
            ordered_slots(jobs, cap, delta, order, keep) for keep in product((0, 1), repeat=len(jobs))
        )
        assert best == page.fixed(jobs, cap, order, delta).cost
        opt = min(opt, best)
    plan = e.methods.decide(main, jobs, cap, delta)
    chosen = ordered_slots(jobs, cap, delta, plan.order, plan.keep)
    assert opt <= chosen == page.fixed(jobs, cap, plan.order, delta).cost
    return dict(capacity=cap, delta=delta, OPT_us=opt, main_F_us=chosen, gap_us=chosen - opt)


def simulate(seqs, cap, delta, name, mode, batch, fit=False):
    custom = name not in (*e.cpu.POLICIES, "D", "D-whole", "D-JIT")
    original = simulator.decide

    def choose(policy, jobs, m, d):
        return e.methods.decide(name, jobs, m, d) if custom else original(policy, jobs, m, d)

    with patch.object(simulator, "decide", choose):
        obs = simulator.simulate(
            seqs,
            cap,
            delta,
            "Ours" if custom else name,
            batch=batch,
            mode=mode,
            profile="paired",
            fit_prefetch=fit,
        )
    assert obs["recoveries"] == sum(map(len, seqs)) and obs["peak_pages"] <= cap
    return {
        k: obs[k]
        for k in ("J_us", "read_pages", "capacity_refusals", "hint_denials", "overridden_pages")
    }


def sensitivity(seqs, cap, delta, main):
    for method in ("D", "E", main):
        for factor in (0.5, 1.0, 2.0):
            edited = [[replace(t, estimate=round(t.estimate * factor)) for t in seq] for seq in seqs]
            # Only u_hat changes, actual service durations and observed gaps are held fixed.
            yield dict(
                policy=method, estimate_x=factor, **simulate(edited, cap, delta, method, "soft", 16)
            )


def variants(snap, cap, delta):
    for method in ("D", "D-whole", "D-JIT", "E"):
        settings = [("force", 1)]
        if method in ("D", "E"):
            settings.extend([("soft", 1), ("force", 4), ("force", 16), ("force", 0)])
        for mode, batch in settings:
            yield dict(
                policy=method, mode=mode, batch=batch, **simulate(snap, cap, delta, method, mode, batch)
            )


def certificates(snap, cap, delta, main):
    for mode, batch, fit in [
        ("force", 1, False),
        ("soft", 1, False),
        ("soft", 4, False),
        ("soft", 16, False),
        ("soft", 16, True),
        ("soft", 0, False),
    ]:
        result = simulate(snap, cap, delta, main, mode, batch, fit)
        if mode == "force":
            assert result["J_us"] == 0
        yield dict(policy=main, mode=mode, batch=batch, fit_prefetch=fit, **result)


def check(task):
    meta, path, main = task
    seqs = e.dataset(path, meta["data_sha256"])[1][meta["pack"]][: meta["n"]]
    cap, delta = meta["capacity"], meta["delta"]
    rows: dict[str, list] = defaultdict(list)
    if len(seqs) < meta["n"]:
        rows["skipped"].append(dict(**meta, turn=0, scope="group", reason="insufficient sessions"))
        return rows
    small = meta["panel"] == "P1b"
    central = small and meta["n"] == 12 and meta["speed_x"] == 1
    if central:
        if any(t.pages > cap for s in seqs for t in s):
            rows["skipped"].append(
                dict(**meta, turn=0, scope="closed", reason="request exceeds capacity")
            )
        else:
            rows["estimates"].extend(dict(**meta, **v) for v in sensitivity(seqs, cap, delta, main))
    for k, turns in enumerate(zip(*seqs), 1):
        common = dict(**meta, turn=k)
        if central and meta["cap_x"] == 1:
            rows["independent"].append(
                dict(
                    dataset=meta["dataset"],
                    pack=meta["pack"],
                    turn=k,
                    **independent(turns[:3], delta, main),
                )
            )
        if max(t.pages for t in turns) > cap:
            rows["skipped"].append(dict(**common, scope="snapshot", reason="request exceeds capacity"))
            continue
        jobs = prewarm(turns, cap)
        category = classify(jobs, cap, delta)
        rows["labels"].append(dict(**common, **category))
        if not small:
            continue
        order = policies.decide("MDD-Base", jobs, cap, delta).order
        pair = fixed_order.paired_retention(jobs, cap, order, delta)
        rows["retention"].append(dict(**common, **pair))
        snap = [[replace(t, use=t.estimate)] for t in turns]
        if central:
            rows["components"].extend(dict(**common, **v) for v in variants(snap, cap, delta))
            if meta["cap_x"] == 1:
                rows["boundaries"].append(dict(**common, **boundary(jobs, cap, delta)))
        if category["label"] == CERT:
            rows["certificates"].extend(
                dict(**common, **v) for v in certificates(snap, cap, delta, main)
            )
    return rows


def grid(path, main, explored=False):
    sha = e.sha(path)
    doc, packs = e.dataset(path, sha)
    cal = packs["cal"]
    for name, seqs in packs.items():
        if name == "cal":
            continue
        if not all(len(s) == 6 for s in seqs):
            raise ValueError("Need six complete transitions")
        sizes = (256, 512) if explored else (8, 12, 16, 20, 128)
        if not explored and path.name == "copilot.json.gz":
            sizes += (256, 512, 1024)
        for n in sizes:
            small = n < 128
            count = 12 if small else n
            ref = e.cpu.calibrated_capacity(cal, min(count, len(cal)))
            if count > len(cal):
                ref = ref * count / len(cal)
            for c, b in product(TIERS, (0.5, 1.0, 2.0)) if small else HIGH:
                meta = dict(
                    dataset=doc["dataset"],
                    data_sha256=sha,
                    pack=name,
                    panel="P1b" if small else ("explored" if explored else "high"),
                    n=n,
                    cap_x=c,
                    speed_x=b,
                    capacity=max(1, round(ref * c)),
                    delta=max(1, round(doc["baseline_page_us"] / b)),
                    calibration="scaled" if count > len(cal) else "direct",
                )
                yield meta, path, main


def aggregate(rows):
    output = {}
    for name in sorted({r["dataset"] for r in rows["labels"]}):

        def select(table):
            return [r for r in rows[table] if r["dataset"] == name]

        labels = select("labels")
        hist = {
            panel: Counter(r["label"] for r in labels if r["panel"] == panel)
            for panel in ("P1b", "high", "explored")
        }
        retention = select("retention")
        assert len(retention) == sum(hist["P1b"].values())
        tiny = select("independent")
        certs = select("certificates")
        assert len(certs) == 6 * hist["P1b"][CERT]
        groups: dict[str, dict] = {}
        for table, fields in (
            ("certificates", ("mode", "batch", "fit_prefetch")),
            ("components", ("policy", "mode", "batch")),
            ("estimates", ("policy", "estimate_x")),
        ):
            for r in select(table):
                key = "/".join([table, *(str(r[k]) for k in fields)])
                item = groups.setdefault(key, dict(count=0, zero=0, J_us=0, refusals=0))
                item["count"] += 1
                item["zero"] += r["J_us"] == 0
                item["J_us"] += r["J_us"]
                item["refusals"] += r["capacity_refusals"]
        output[name] = dict(
            labels=hist,
            skips=Counter(r["scope"] for r in select("skipped")),
            thresholds=len(select("boundaries")),
            independent=len(tiny),
            main_hits=sum(r["gap_us"] == 0 for r in tiny),
            fixed_MDD=dict(
                count=len(retention),
                exact_wins=sum(r["exact_J_us"] < r["control_J_us"] for r in retention),
                LRU_F_us=sum(r["control_J_us"] for r in retention),
                exact_F_us=sum(r["exact_J_us"] for r in retention),
            ),
            groups=groups,
        )
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", choices=SOURCES, nargs="+", default=list(SOURCES))
    p.add_argument("--workers", type=int, choices=(1, 2), default=2)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not __debug__:
        raise ValueError("Run without -O")
    lock = e.LAB / "selection/lock.json"
    locked = matrix.read(lock)
    for name, checksum in locked["checksums"].items():
        if e.sha(lock.parent / name) != checksum:
            raise ValueError("Selection evidence differs from the lock")
    chosen = locked["main"]
    sources = e.sources(chosen)
    sources[e.relative(lock)] = e.sha(lock)
    for f in (
        Path(__file__).resolve(),
        Path(motivation.__file__),
        Path(frontier.__file__),
        Path(fixed_order.__file__),
    ):
        sources[e.relative(f)] = e.sha(f)
    tasks = [task for data in args.sources for task in grid(DATA / f"{data}.json.gz", chosen)]
    for data in args.sources:
        if data != "copilot":
            tasks.extend(grid(DATA.parent / f"{data}_xl.json.gz", chosen, True))
    version = e.digest([sources, chosen])
    keys = {e.digest([version, m]): (m, path, n) for m, path, n in tasks}
    assert len(keys) == len(tasks)
    dest = OUT / e.digest(list(keys))[:12]
    cache = OUT / "cache"
    missing = {k: task for k, task in keys.items() if not (cache / f"{k}.json").is_file()}
    print(dest, len(keys), "groups", len(missing), "new", flush=True)
    if args.dry_run:
        return
    if missing:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i, (key, part) in enumerate(zip(missing, pool.map(check, missing.values())), 1):
                matrix.dump(cache / f"{key}.json", dict(rows=part, checksum=e.digest([key, part])))
                if i % 40 == 0:
                    print(i, "completed", flush=True)
    rows: dict[str, list] = defaultdict(list)
    for key in keys:
        block = matrix.read(cache / f"{key}.json")
        if block["checksum"] != e.digest([key, block["rows"]]):
            raise ValueError(f"Invalid cached group {key}")
        for name, part in block["rows"].items():
            rows[name].extend(part)
    dest.mkdir(parents=True, exist_ok=True)
    matrix.dump(dest / "summary.json", aggregate(rows))
    for name, table in rows.items():
        e.cpu.write_csv(dest / f"{name}.csv", table)
    manifest = dict(
        main=chosen,
        sources=sources,
        groups=len(keys),
        inputs={e.relative(path): m["data_sha256"] for m, path, _ in tasks},
        counts={k: len(v) for k, v in rows.items()},
        files={p.name: e.sha(p) for p in [dest / "summary.json", *sorted(dest.glob("*.csv"))]},
    )
    matrix.dump(dest / "manifest.json", manifest)
    print(manifest["counts"])


if __name__ == "__main__":
    main()
