"""Copilot cal only. P3a's live event loop with private integer page counts.

No radix-tree split failures, DMA, file I/O, GPU or wall-clock feedback. The
planner sees a remaining-gap estimate and the shared hold estimate.
Only the driver knows how that session will change on its next suspension.
"""

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

LAB = Path(__file__).resolve().parents[2] / "lab"
sys.path.insert(0, str(LAB))
import select_main  # noqa: E402
from unified.backends.sglang.host_replay import PAGE, replay_chain  # noqa: E402
from unified.backends.simulator import Simulator  # noqa: E402
from unified.executor.reclamation import protocol  # noqa: E402
from unified.policies.lab import LabPolicy  # noqa: E402


def _group(n, offset):
    cal, _ = select_main.calibration("copilot")
    if n <= 0 or offset < 0 or offset + n > len(cal):
        raise ValueError("invalid calibration slice")
    profile = json.loads((LAB / "unified/results/local_profile.json").read_bytes())
    sessions = []
    for i, turns in enumerate(cal[offset : offset + n]):
        targets = [min(16, max(4, round(t.pages / PAGE))) for t in turns]
        if len(targets) != 6:
            raise ValueError("expected six suspensions")
        # The storage adapter only consumes token lengths.
        sessions.append(
            dict(
                key=f"s{i}",
                gaps=[t.gap for t in turns],
                targets=targets,
                inputs=[range(p * PAGE) for p in targets],
            )
        )
    return dict(
        sessions=sessions,
        turns=6,
        host=320,
        gpu=160,
        batch=16,
        max_running=16,
        hold_us=profile["hold_us"],
        page_us=profile["page_us"],
    )


class _Pages(Simulator):
    """Start empty, charging both write growth and an in-flight read to L2."""

    def __init__(self, group):
        self.capacity = {tier: group[tier] for tier in ("host", "gpu")}
        self.copies = {
            tier: {r["key"]: 0 for r in group["sessions"]} for tier in self.capacity
        }
        self.page_us = group["page_us"]
        self.pins = {}
        self.storage = self.write_reserved = self.inflight = 0
        self.allocation = self.deadline = None
        self.last_io = (0, 0)

    def host_free(self):
        return (
            self.capacity["host"]
            - sum(self.copies["host"].values())
            - self.inflight
            - self.write_reserved
        )

    def reserve(self, t):
        if self.host_free() < t.count:
            raise ValueError("unfunded read")
        handle = super().reserve(t)
        if handle is not None:
            self.inflight = t.count
        return handle

    def cancel(self, serial):
        super().cancel(serial)
        self.inflight = 0

    def observe(self, row):
        return replace(row, host=self.copies["host"][row.key], host_locked=0)

    def sample(self, rows, ticket):
        current, gpu, host, disk = super().sample(rows, ticket)
        host = replace(host, write_reserved=self.write_reserved)
        if host.free != self.host_free() or host.free < 0:
            raise ValueError("host allocation mismatch")
        return current, gpu, host, disk

    def write_prefix(self, key, tokens):
        old, new = self.copies["host"][key], len(tokens) // PAGE
        growth = max(0, new - old)
        if growth > self.host_free():
            raise ValueError("unfunded write")
        self.copies["host"][key] = new
        self.storage += growth
        return dict(start=old, count=growth, write_us=0)


class _History(LabPolicy):
    """Hide the current gap until its return notification, as in HIGH.md."""

    def __init__(self):
        super().__init__("Ours")
        self.opened = {}
        self.previous = {}

    def observe(self, event):
        if event["kind"] == "suspend":
            self.opened[event["key"]] = event["at"]
        elif event["kind"] == "return":
            key = event["key"]
            self.previous[key] = event["due"] - self.opened[key]

    def decide(self, s):
        def forecast(r):
            if r.phase != "waiting" or s.returned(r):
                return r
            prior = self.previous.get(r.key, r.pages * s.page_us)
            due = max(s.now + s.page_us, self.opened[r.key] + prior)
            return replace(r, due=due)

        return super().decide(replace(s, requests=tuple(map(forecast, s.requests))))


class _Stats:
    """Reduce receipts as they arrive, without retaining serialized snapshots."""

    def __init__(self):
        self.seen = set()
        self.waits = []
        self.replans = self.planning_ns = self.admitted = self.admission = 0
        self.issues = self.read_pages = self.reread = self.prefetch = 0
        self.written = self.evicted = self.shrunk = 0

    def emit(self, kind, at, version, **event):
        if kind == "decision":
            self.replans += 1
            self.planning_ns += event["planning_ns"]
        elif kind == "issue":
            self.issues += 1
            self.prefetch += not event["demand"]
            self.read_pages += event["count"]
            for page in range(event["start"], event["start"] + event["count"]):
                key = event["key"], event["turn"], page
                self.reread += key in self.seen
                self.seen.add(key)
        elif kind == "ready":
            self.waits.append(at - event["due"])
        elif kind == "admit":
            self.admitted += 1
            self.admission += at - event["due"]
        elif kind == "host_write":
            self.written += event["count"]
        elif kind == "host_shrink":
            self.shrunk += event["count"]
        elif kind == "evict":
            self.evicted += event["count"]
        return dict(kind=kind, at=at, **event)


def _run(choose, group, log, *, history=False):
    backend = _Pages(group)
    method = _History() if history else LabPolicy("Ours")
    method.plugin = SimpleNamespace(decide=choose)
    replay_chain(
        group,
        backend,
        method,
        log,
        protocol("Ours", "lru"),
        backend.copies["host"].__getitem__,
    )
    if backend.inflight or backend.write_reserved or backend.pins:
        raise ValueError("outstanding reservations")
    return sum(backend.copies["host"].values())


def replay(choose, n=128, offset=0, *, history=False):
    """Run one six-turn slice. J_us sums tool-return to readiness, excluding admission."""
    stats = _Stats()
    final = _run(choose, _group(n, offset), stats, history=history)
    waits = sorted(stats.waits)
    if len(waits) != 6 * n or stats.admitted != len(waits) or waits[0] < 0:
        raise ValueError("incomplete recovery wave")
    if stats.written + stats.read_pages - stats.evicted - stats.shrunk != final:
        raise ValueError("unaccounted pages")
    return dict(
        J_us=sum(waits),
        admission_us=stats.admission,
        recoveries=len(waits),
        p99_us=waits[(99 * len(waits) - 1) // 100],
        replans=stats.replans,
        plan_cpu_ms=stats.planning_ns / 1e6,
        issues=stats.issues,
        prefetch_reads=stats.prefetch,
        read_pages=stats.read_pages,
        reread_pages=stats.reread,
        evicted_pages=stats.evicted,
        written_pages=stats.written,
    )
