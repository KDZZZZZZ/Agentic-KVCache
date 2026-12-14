"""Calibration-only eviction probe. The production simulator stays unchanged."""

from pathlib import Path
import inspect
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "lab"))
import quick_eval as q  # noqa: E402

e = q.e


def replay(rule):
    source = inspect.getsource(e.simulator.simulate)
    old = "if common_lru or (paired and policy in ('A','B')):"
    assert source.count(old) == 1
    source = source.replace(
        old,
        """if common_lru and rule != 'base':
                    reorder(rule, victims, due, hot, n, now, delta, i, touched)
                elif common_lru or (paired and policy in ('A','B')):""",
    )
    ns = dict(vars(e.simulator), rule=rule, reorder=reorder)
    exec(compile(source, "<probe>", "exec"), ns)
    return ns["simulate"]


def reorder(rule, victims, due, hot, n, now, delta, i, touched):
    # The simulator builds its victim list in reverse plan order.
    if rule == "early" and due[i] <= now:
        victims.sort(key=lambda v: (touched[v], v))
    elif rule == "slack":
        victims.sort(
            key=lambda v: max(0, due[v] - now) - (n[v] - hot[v]) * delta, reverse=True
        )


def losses(events, n):
    """Disjoint evictions of unread transfers, inherited pages and initial pages."""
    fresh = [0] * n
    wasted = inherited = initial = 0
    for event in events:
        i = event["i"]
        kind = event["event"]
        if kind == "read_complete":
            fresh[i] += event["pages"]
        elif kind == "resume":
            fresh[i] = 0
        elif kind == "evict":
            lost = min(fresh[i], event["pages"])
            fresh[i] -= lost
            wasted += lost
            if event["turn"]:
                inherited += event["pages"] - lost
            else:
                initial += event["pages"] - lost
    return wasted, inherited, initial


def run(rule):
    simulate = replay(rule)
    controls = q.references()
    rows = []
    for data in q.selection.SOURCES:
        cal, delta = q.selection.calibration(data)
        for n in q.selection.RULE["n"]:
            for x in q.selection.RULE["capacities"]:
                cap = round(e.cpu.calibrated_capacity(cal, n) * x)
                out = simulate(
                    cal[:n],
                    cap,
                    delta,
                    policy="Ours",
                    batch=16,
                    profile="paired",
                    mode="soft",
                    actions=True,
                )
                assert out["recoveries"] == 6 * n and out["peak_pages"] <= cap
                saved = controls[data, n, x, "Ours"] - out["J_us"]
                if rule == "base":
                    assert saved == 0
                evictions = losses(out["events"], n)
                assert sum(evictions) == out["evicted_pages"]
                rows.append(
                    (
                        saved,
                        out["J_us"],
                        out["read_pages"],
                        out["plan_cpu_ms"],
                        *evictions,
                    )
                )
                print(rule, data, n, x, *rows[-1])
    s = [r[0] for r in rows]
    print(
        rule,
        "total",
        *map(sum, zip(*rows)),
        "W/T/L",
        sum(v > 0 for v in s),
        s.count(0),
        sum(v < 0 for v in s),
        "worst",
        min(s),
        flush=True,
    )


if __name__ == "__main__":
    q.selection.verify_lock()
    rules = ("base", "tail", "early", "slack")
    print("rule data n cap_x saved_us J_us reads planner_ms wasted inherited initial")
    for rule in sys.argv[1:] or rules:
        if rule not in rules:
            raise ValueError(rule)
        run(rule)
