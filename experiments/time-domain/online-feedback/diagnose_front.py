"""Replay the FreeInferenceXL cal regression and switch back to Ours after plan k.

Plan and turn numbers are one-based. Session IDs are zero-based simulator IDs.
The switch is a retrospective intervention, never an online selection rule.
"""

import csv
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "read-order"))
import online_check as online  # noqa: E402

OUT = HERE / "results"


def save(label, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT / f"front_{label}.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def replay(traces, cap, delta, methods, stop):
    count = 0

    def choose(policy, jobs, capacity, step):
        nonlocal count
        count += 1
        name = "Endpoint-Front" if stop is None or count <= stop else "Ours"
        return methods[name](jobs, capacity, step)

    with patch.object(online.e.simulator, "decide", choose):
        out = online.e.simulator.simulate(
            traces,
            cap,
            delta,
            policy="Ours",
            batch=16,
            profile="paired",
            mode="soft",
            respect_order=True,
            refresh_on_return=True,
            actions=True,
            trace_plans=True,
        )
    assert out["recoveries"] == 240 and out["peak_pages"] <= cap
    return out


def plans(out):
    return [t for t in out["events"] if t["event"] == "plan"]


def milestones(out, label):
    """First attempted/accepted reads and the delayed fourth turn of session 23."""
    k = 0
    seen = set()
    fourth = False
    for t in out["events"]:
        if t["i"] == 23 and t["event"] == "tool_wait":
            fourth = t["turn"] == 3
        if t["event"] == "plan":
            k += 1
            if 23 not in t["pending"]:
                continue
            i = t["pending"].index(23)
            n, hot, _, _ = t["jobs"][i]
            if fourth:
                yield dict(
                    front_through_plan=label,
                    plan=k,
                    at_us=t["at"],
                    event="plan",
                    session=23,
                    rank=t["order"].index(23) + 1,
                    hot=hot,
                    keep=t["keep"][i],
                    pages=n,
                )
        elif k in (25, 54, 55, 56) and t["event"] in ("read_denied", "read_start"):
            key = k, t["event"]
            if key not in seen:
                seen.add(key)
                yield dict(
                    front_through_plan=label,
                    plan=k,
                    at_us=t["at"],
                    event=t["event"],
                    session=t["i"],
                    rank="",
                    hot="",
                    keep="",
                    pages=t.get("pages", t.get("wanted")),
                )


def decisions(out, methods, delta):
    """Price both orders on the same inputs visited by Endpoint-Front."""
    rows = []
    for k, event in enumerate(plans(out), 1):
        jobs, cap = event["jobs"], event["cap"]
        options = {m: methods[m](jobs, cap, delta) for m in ("Ours", "Endpoint-Front")}
        if options["Ours"] == options["Endpoint-Front"]:
            continue
        for method, p in options.items():
            f = online.e.page.fixed(jobs, cap, p.order, delta)
            cost, starts, ends = online.e.page.replay(jobs, cap, p.order, p.keep, delta)
            assert f.keep == p.keep
            for rank, i in enumerate(p.order, 1):
                n, hot, w, u = jobs[i]
                rows.append(
                    dict(
                        plan=k,
                        at_us=event["at"],
                        method=method,
                        capacity=cap,
                        K=f.K,
                        F_us=f.cost,
                        I_us=cost,
                        rank=rank,
                        session=event["pending"][i],
                        pages=n,
                        hot=hot,
                        w_us=w,
                        estimate_us=u,
                        keep=p.keep[i],
                        ordered_us=f.starts[i],
                        immediate_us=starts[i],
                        read_done_us=ends[i],
                    )
                )
    return rows


def recoveries(out):
    rows: dict[tuple[int, int], dict[str, int]] = {}
    for t in out["events"]:
        key = t["i"], t["turn"] + 1
        row = rows.setdefault(key, dict(read_pages=0, evicted_pages=0))
        if t["event"] in ("read_start", "evict"):
            field = "read_pages" if t["event"] == "read_start" else "evicted_pages"
            row[field] += t["pages"]
        elif t["event"] == "resume":
            row.update(due_us=t["due"], resume_us=t["at"], wait_us=t["at"] - t["due"])
        elif t["event"] == "release":
            row.update(release_us=t["at"])
    assert len(rows) == 240
    for field in ("read_pages", "evicted_pages", "wait_us"):
        assert (
            sum(r[field] for r in rows.values())
            == out["J_us" if field == "wait_us" else field]
        )
    return rows


def main():
    online.q.selection.verify_lock()
    cal, d = online.q.selection.calibration("freeinference_xl")
    cap = round(online.e.cpu.calibrated_capacity(cal, 40) * 0.5)
    methods = online.planners()
    summary, turns, events, branch = [], [], [], {}
    for stop in (0, 25, 54, 55, 56, None):
        out = replay(cal[:40], cap, d, methods, stop)
        label = "all" if stop is None else stop
        summary.append(
            dict(
                front_through_plan=label,
                capacity=cap,
                delta_us=d,
                **{
                    k: out[k]
                    for k in (
                        "J_us",
                        "read_pages",
                        "evicted_pages",
                        "overridden_pages",
                        "capacity_refusals",
                        "replans",
                    )
                },
            )
        )
        if stop in (55, 56):
            branch[stop] = plans(out)
        if stop in (0, 55, None):
            events.extend(milestones(out, label))
            for (session, turn), row in sorted(recoveries(out).items()):
                turns.append(
                    dict(front_through_plan=label, session=session, turn=turn, **row)
                )
    assert summary[0]["J_us"] == 678585500 and summary[-1]["J_us"] == 754384000
    assert summary[-1]["read_pages"] - summary[0]["read_pages"] == 9359
    assert branch[55][56:113] == branch[56][56:113]
    assert branch[55][113] != branch[56][113]
    records = decisions(out, methods, d)
    assert {r["plan"] for r in records} == {25, 54, 55, 56}
    save("switch", summary)
    save("turns", turns)
    save("choices", records)
    save("events", events)
    print(
        "Verified FreeInferenceXL cal N40 x0.5, six interventions, 240 recoveries each."
    )


if __name__ == "__main__":
    main()
