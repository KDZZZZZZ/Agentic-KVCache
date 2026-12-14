"""Rebuild the P3-v1 comparison and audit actual issues on the new paths only."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import accumulate
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1] / "lab"
OUT = HERE / "results"
sys.path.insert(0, str(LAB))
from p3_v1.baseline import Baseline  # noqa: E402
from p3_v1.runner import digest, read_result  # noqa: E402
from p3_v1.runtime import activate, candidate, sha  # noqa: E402

NEW = ("Rank-Reserve", "Rank-Now", "Rank-Frontier")
OLD = (
    "Dynasearch-1T",
    "Dynasearch-3T",
    "FBSC",
    "MDD-Exact",
    "Dynasearch-1T-Ours",
    "Dynasearch-3T-Ours",
    "Dynasearch-1T-H",
    "Dynasearch-1T-H-First",
)


def write(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT / name).open("w", encoding="utf8", newline="") as stream:
        w = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def tight(jobs, cap, p, b):
    due = [i for i, (n, r, w, _) in enumerate(jobs) if not w and n > r]
    if not due:
        return None
    head = next(i for i in p.order if i in due)
    x = min(jobs[i][0] - jobs[i][1] for i in due)
    paid = sum(n for n, r, w, _ in jobs if n == r and not w)
    work = accumulate(sorted(jobs[i][0] - jobs[i][1] for i in due))
    size = accumulate(sorted(jobs[i][0] for i in due))
    debt = accumulate(sorted(jobs[i][0] - p.keep[i] - x * (i == head) for i in due))
    lower = [max(m, n - (cap - x - b - paid)) - x for m, n in zip(work, size)]
    sums = list(debt)
    if (
        sums[0] != 0
        or sum(p.keep) + x + b > cap
        or any(obs < ref for obs, ref in zip(sums, lower))
    ):
        raise ValueError("rank or first-read capacity violation")
    return sums == lower


def actions(log, name, row):
    # Replay the archived projection; current policy code never sees the next event.
    from unified.core.events import events
    from unified.core.state import Snapshot
    from unified.policies.lab import project, engine
    from unified.policies.registry import policy
    import rank_first

    single = LAB / "planners/Dynasearch-1T.py"
    clock = engine.plugin(single, sha(single)).decide
    chosen = policy("p1:" + str(LAB / "planners" / (name + ".py")))
    reserve = name != "Rank-Now"
    totals = Counter(
        dict.fromkeys(
            (
                "decisions",
                "atomic",
                "cohort",
                "tight",
                "cut_diff",
                "issues",
                "projected_issues",
                "same_head",
                "cohort_issues",
                "cohort_match",
                "head_diff_1T",
                "keep_diff_1T",
                "pages",
            ),
            0,
        )
    )
    for event in events(log):
        if event["kind"] == "decision":
            s = Snapshot.decode(event["snapshot"])
            totals["decisions"] += 1
            if s.batch != 16 or chosen.decide(s).encode() != event["plan"]:
                raise ValueError("saved plan differs from current candidate")
            keys, jobs, cap = project(s)
            cohort = (
                chosen.plugin.frontier(jobs, s.page_us)
                if name == "Rank-Frontier"
                else jobs
            )
            a = (
                rank_first.atomic(cohort, cap, s.page_us, reserve=reserve)
                if jobs
                else None
            )
            cert = None
            if a:
                totals["atomic"] += 1
                peer = rank_first.atomic(cohort, cap, s.page_us, reserve=not reserve)
                totals["cut_diff"] += a.keep != peer.keep
                cert = tight(cohort, cap, a, s.batch if reserve else 0)
                totals["cohort"] += cert is not None
                totals["tight"] += bool(cert)
        elif event["kind"] == "issue":
            if event["version"] != s.version:
                raise ValueError("stale read")
            totals["issues"] += 1
            totals["pages"] += event["count"]
            if not a:
                continue
            readers = {i for i, (n, r, _, _) in enumerate(jobs) if n > r}
            if not readers:
                continue
            head = next(i for i in a.order if i in readers)
            match = keys[head].key == event["key"]
            totals["projected_issues"] += 1
            totals["same_head"] += match
            totals["cohort_issues"] += cert is not None
            totals["cohort_match"] += cert is not None and match
            other = clock(jobs, cap, s.page_us)
            totals["head_diff_1T"] += head != next(
                i for i in other.order if i in readers
            )
            totals["keep_diff_1T"] += a.keep != other.keep
    if totals["decisions"] != row["decisions"] or totals["pages"] != row["read_pages"]:
        raise ValueError("incomplete log")
    return totals


def dispatch(stream, row, stage, n, name):
    """Evaluate realized issues on each planner's own states, including skipped heads."""
    from unified.policies.lab import project
    from unified.core.state import Snapshot

    counts = Counter(
        dict.fromkeys(
            (
                "issues",
                "contended",
                "due_issues",
                "outside_projection",
                "future_ahead",
                "earlier_prefetch",
                "earliest",
                "shortest",
                "rank_head",
                "longer_pages",
                "enough_for_batch",
                "read_pages",
            ),
            0,
        )
    )
    version = None
    for e in stream:
        if e["kind"] == "decision":
            version, snap, plan = e["version"], e["snapshot"], e["plan"]
        if e["kind"] != "issue":
            continue
        if e["version"] != version:
            raise ValueError("issue missing decision")
        s = Snapshot.decode(snap)
        rows, jobs, cap = project(s)
        counts["issues"] += 1
        counts["read_pages"] += e["count"]
        demand = [
            (size - hot, size, i)
            for i, (size, hot, w, _) in enumerate(jobs)
            if size > hot and not w
        ]
        if not demand:
            continue
        counts["contended"] += len(demand) > 1
        counts["due_issues"] += 1
        actual = next((i for i, r in enumerate(rows) if r.key == e["key"]), None)
        if actual is None:
            counts["outside_projection"] += 1
            continue
        size, hot, w, _ = jobs[actual]
        x, _, h = min(demand)
        completion = max(w, (size - hot) * s.page_us)
        counts["earliest"] += completion == min(
            max(gap, (pages - r) * s.page_us) for pages, r, gap, _ in jobs if pages > r
        )
        if w:
            counts["future_ahead"] += 1
            counts["earlier_prefetch"] += completion < x * s.page_us
            continue
        counts["shortest"] += size - hot == x
        counts["rank_head"] += actual == h
        counts["longer_pages"] += size - hot - x
        # Convert absolute retention back to projected pages. Do not assume the
        # original plan protected the reader's own prefix.
        occupied = size + sum(
            max(0, plan["retention"][r.key] - (r.pages - job[0]))
            for i, (r, job) in enumerate(zip(rows, jobs))
            if i != actual
        )
        counts["enough_for_batch"] += occupied + s.batch <= cap
    if counts["read_pages"] != int(row["read_pages"]):
        raise ValueError("dispatch page mismatch")
    return dict(stage=stage, n=n, method=name, **counts)


def original_issues(base, stage, n, row):
    from unified.core.events import events
    from zipfile import ZipFile

    if stage == "a":
        name = "shared-host/" + row["log"]
        expected = row["sha256"]
    else:
        name = f"shared-six/{row['run']}/{row['attempt']}/events.jsonl.gz"
        expected = row["raw"]["events.jsonl.gz"]
    with ZipFile(base.home / "evidence.zip") as z:
        if sha256(z.read(name)).hexdigest() != expected:
            raise ValueError("changed baseline events")
        with z.open(name) as raw:
            return dispatch(events(raw), row, stage, n, "Ours")


def report(base, stage):
    from unified.protocols.trial import workload, engine
    from unified.core.events import events

    sizes = base.lock["sizes"]
    ref = {n: {k: base.rows[stage, n, k] for k in base.lock["policies"]} for n in sizes}

    index, audit = {}, []
    issued = [original_issues(base, stage, n, ref[n]["Ours"]) for n in sizes]
    for name in OLD + NEW:
        _, source = candidate(name)
        identity = dict(
            version="P3-v1",
            release=base.lock["release"]["sha256"],
            stage=stage,
            binding=sha(LAB / "p3_v1/binding.py"),
            **source,
        )
        directory = LAB / "unified/runs/v1-candidates" / digest(identity)
        for n in sizes:
            group = workload(
                dict(
                    pack="test1",
                    tier="tight",
                    max_running=16,
                    admission="ready",
                    size=n,
                    profile=base.gpu["options"]["profile"],
                )
            )
            folder = directory / str(n)
            row = read_result(
                folder, dict(identity, size=n, input=engine.digest(group))
            )
            if row is None:
                raise FileNotFoundError(folder)
            base.compare(stage, n, row)
            ref[n][name] = row
            if name in NEW or name == "Dynasearch-1T":
                (log,) = folder.rglob("events.jsonl.gz")
                issued.append(dispatch(events(log), row, stage, n, name))
            if name in NEW:
                counts = actions(log, name, row)
                audit.append(dict(stage=stage, n=n, method=name, **counts))
                print(
                    name,
                    n,
                    counts["cohort_match"],
                    "/",
                    counts["cohort_issues"],
                    flush=True,
                )
            index[f"{name}/{n}"] = dict(
                folder=directory.name, sha256=sha(folder / "result.json")
            )

    metric = "ready_us" if stage == "a" else "first_us"
    summary = []
    for n, methods in ref.items():
        for name, row in methods.items():
            decisions = int(row.get("decisions", row.get("decisions_verified", 0)))
            summary.append(
                dict(
                    stage=stage,
                    n=n,
                    method=name,
                    recoveries=row["n"],
                    ready_us=row["ready_us"],
                    admission_us=row["admission_us"],
                    first_us=row.get("first_us"),
                    read_pages=row["read_pages"],
                    reread_pages=row.get("reread_pages"),
                    decisions=decisions,
                    planning_ns=row["planning_ns"],
                    mean_plan_us=round(int(row["planning_ns"]) / decisions / 1000, 3),
                    gain_ours_pct=round(
                        100 * (1 - row[metric] / methods["Ours"][metric]), 4
                    ),
                    gain_1T_pct=round(
                        100 * (1 - row[metric] / methods[OLD[0]][metric]), 4
                    ),
                )
            )
    write(f"p3{stage}.csv", summary)
    write(f"dispatch_{stage}.csv", issued)
    write(f"actions_{stage}.csv", audit)
    manifest = dict(
        release=base.lock["release"]["sha256"],
        results=index,
        data={
            p.name: sha(p)
            for p in (
                OUT / f"p3{stage}.csv",
                OUT / f"actions_{stage}.csv",
                OUT / f"dispatch_{stage}.csv",
            )
        },
    )
    (OUT / f"p3{stage}.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("a", "b"))
    stage = cli.parse_args().stage
    base = Baseline()
    with TemporaryDirectory() as tmp:
        activate(base, stage, Path(tmp))
        report(base, stage)
