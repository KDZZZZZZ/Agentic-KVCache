"""Dispatch-v1 file and host-memory comparison on the archived A event clock.

Use the archived demand-first run. Replay plan and mdd only on cache misses.
The original host allocator, validation, LRU, order barriers and inputs are kept.
"""

import argparse
import csv
from hashlib import sha256
from inspect import getsource
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from dispatch_rules import Dispatch
from physical import HERE, LAB, Baseline, activate, independent, require, sha
from p3_v1.runner import check_machine, digest, measure, read_result, save_result

RUNS = LAB / "unified/runs/dispatch-host-v1"


def eligible(s, *, mode):
    from unified.executor.scheduler import Scheduler

    plan = list(Scheduler.eligible(s))
    order = list(
        Dispatch(mode).offers(
            plan,
            lambda k: s.rows[k].due <= s.now,
            lambda k: s.rows[k].due - s.now,
            lambda k: s.rows[k].pages - s.rows[k].host,
            s.page_us,
        )
    )
    require(
        order == independent(plan, s.rows, s.now, s.page_us, mode),
        "different two-job costs",
    )
    return order


def key(base, mode, size):
    return dict(
        version="dispatch-host-v1",
        stage="a",
        release=base.lock["release"]["sha256"],
        size=size,
        mode=mode,
        input=base.rows["a", size, "Ours"]["input"],
        binding=sha(LAB / "p3_v1/binding.py"),
        dispatch=sha(HERE / "dispatch_rules.py"),
        hook=digest(getsource(eligible)),
        checker=digest(getsource(independent)),
        policy="Ours",
        profile=base.gpu["options"]["profile"],
    )


def audited(path, mode, n):
    """Replace the demand-first assertion with an independently checked receipt.

    The logical clock, byte verification, allocation, retention, and all of
    the archived per-session checks stay unchanged. This hook only sees logs.
    """
    from unified.audit.host import audit
    from unified.core.events import events
    from frozen_offers import inspect

    code = getsource(audit)
    before = 'require(demands <= deferred, "prefetch bypassed untried demand")'
    after = (
        'require((version, key, now, e["ticket"]) in approved, "unverified dispatch")'
    )
    require(code.count(before) == 1, "host audit changed")

    def check(rows, group, name, rule):
        approved = set()

        def observe():
            for event in rows:
                if event["kind"] == "issue":
                    approved.add(
                        tuple(event[k] for k in ("version", "key", "at", "ticket"))
                    )
                yield event

        counts = inspect(observe(), "a", n, actual=mode, verify_order=independent)
        require(len(approved) == counts["issues"], "repeated ticket")
        env = dict(audit.__globals__, approved=approved)
        exec(
            compile(code.replace(before, after), "<dispatch-host-v1 audit>", "exec"),
            env,
        )
        stats = env["audit"](events(path), group, name, rule)
        require(stats["read_pages"] == counts["pages"], "missing read receipts")
        return stats

    return check


def recover(base, dest, identity, group):
    """Read the one finished physical trace rejected by the old demand-first audit."""
    from unified.audit.parity import parity
    from unified.core.events import events
    from unified.executor.reclamation import protocol
    from unified.policies.registry import policy

    path = dest / "pending.jsonl.gz"
    require(
        identity["mode"] == "plan"
        and identity["size"] == 128
        and dest.name
        == "ad92740c8d325b0a4375a43323c6844d10ddd2d96745dea90c2662d620ac95d1"
        and sha(path)
        == "ea564ef05f47f7a49ae510a44e0aace4731368b89af0204ce3df4130193bed43",
        "not the known completed trace",
    )
    require(not (dest / "result.json").exists(), "already recorded")
    rule = protocol("Ours", "lru")
    group = dict(group, hold_us=identity["profile"]["hold_us"])
    stats = audited(path, "plan", 128)(events(path), group, "Ours", rule)
    count = parity(events(path), policy("Ours"))
    # The driver reached its audit after checking the drain. Do not invent
    # a recorded free-slot reading for this one recovered run.
    row = dict(
        policy="Ours",
        size=128,
        effective_reclaim=rule.mode,
        respect_order=rule.respect_order,
        available_pages=None,
        decisions=count,
        **stats,
        log=path.name,
        sha256=sha(path),
        input=identity["input"],
        recovered=True,
    )
    base.compare("a", 128, row)
    save_result(dest, identity, row, {path.name: sha(path)})
    marker = dest / "running"
    if marker.is_file() and marker.stat().st_size == 0:
        marker.rename(dest / "initial-audit-interrupted")
    return row


def run(base, storage, action):
    from unified.protocols.trial import workload, engine
    from unified.backends.sglang.host_replay import HostScheduler
    from unified.core.events import events
    from frozen_offers import inspect

    if action == "run":
        require(storage is not None, "supply the frozen WSL storage directory")
        check_machine(base, "a", dict(storage=storage))
    rows = []
    with ZipFile(base.home / "evidence.zip") as archive:
        for n in base.lock["sizes"]:
            ref = base.rows["a", n, "Ours"]
            spec = dict(
                pack="test1",
                tier="tight",
                max_running=16,
                admission="ready",
                size=n,
                policy="Ours",
                profile=base.gpu["options"]["profile"],
            )
            group = workload(spec)
            require(engine.digest(group) == ref["input"], "changed host input")
            for mode in ("base", "plan", "mdd"):
                identity = key(base, mode, n)
                dest = RUNS / digest(identity)
                if mode == "base":
                    result = ref
                    folder = "shared-host/" + ref["log"]
                    require(
                        sha256(archive.read(folder)).hexdigest() == ref["sha256"],
                        "changed baseline log",
                    )
                    with archive.open(folder) as original:
                        counts = inspect(events(original), "a", n, actual=mode)
                else:
                    result = read_result(dest, identity)
                    if (
                        action == "recover"
                        and result is None
                        and (dest / "pending.jsonl.gz").exists()
                    ):
                        result = recover(base, dest, identity, group)
                    if action in ("plan", "recover"):
                        print(n, mode, "cached" if result else "missing", flush=True)
                        continue
                    if result is None:
                        require(action == "run", "missing host results")
                        dest.mkdir(exist_ok=True, parents=True)
                        require(
                            not (dest / "pending.jsonl.gz").exists(),
                            "unfinished host log",
                        )
                        with (dest / "running").open("x"):
                            require(
                                not (dest / "result.json").exists(),
                                "concurrent completion",
                            )

                            def select(s, rule=mode):
                                return eligible(s, mode=rule)

                            from unified.backends.sglang import host_check

                            with (
                                patch.object(HostScheduler, "eligible", select),
                                patch.object(
                                    host_check,
                                    "audit",
                                    audited(dest / "pending.jsonl.gz", mode, n),
                                ),
                            ):
                                result, evidence = measure(
                                    "a", dest, spec, group, dict(storage=storage)
                                )
                            result["input"] = identity["input"]
                            base.compare("a", n, result)
                            counts = inspect(
                                events(dest / result["log"]), "a", n, actual=mode
                            )
                            require(
                                counts["pages"] == result["read_pages"], "missing pages"
                            )
                            save_result(dest, identity, result, evidence)
                        (dest / "running").unlink()
                    folder = (dest / result["log"]).relative_to(RUNS).as_posix()
                    counts = inspect(events(dest / result["log"]), "a", n, actual=mode)
                base.compare("a", n, result)
                require(
                    result["respect_order"]
                    and result["effective_reclaim"] == "lru"
                    and (
                        result["available_pages"] == 320
                        or (
                            result.get("recovered")
                            and n == 128
                            and mode == "plan"
                            and result["available_pages"] is None
                        )
                    ),
                    "different execution profile",
                )
                require(counts["pages"] == result["read_pages"], "missing reads")
                print(n, mode, result["ready_us"], flush=True)
                rows.append(
                    dict(
                        n=n,
                        mode=mode,
                        recoveries=result["n"],
                        ready_us=result["ready_us"],
                        admission_us=result["admission_us"],
                        read_pages=result["read_pages"],
                        verified_pages=result["verified_pages"],
                        decisions=result["decisions"],
                        offers=counts["offers"],
                        issues=counts["issues"],
                        folder=folder,
                        events_sha256=result["sha256"],
                        recovered=result.get("recovered", False),
                    )
                )
    if action not in ("plan", "recover"):
        require(len(rows) == 9, "incomplete comparison")
        with (HERE / "results/current_files.csv").open(
            "w", encoding="utf8", newline=""
        ) as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("plan", "run", "summary", "recover"))
    cli.add_argument("--storage", type=Path)
    cli.add_argument("--runtime", type=Path)
    args = cli.parse_args()
    base = Baseline()
    with TemporaryDirectory(prefix="dispatch-host-") as tmp:
        activate(base, "a", Path(tmp))
        if args.runtime:
            sys.path.insert(0, str(args.runtime.resolve() / "python"))
        run(base, args.storage.resolve() if args.storage else None, args.action)
