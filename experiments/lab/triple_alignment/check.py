"""Offline first-decision audit. Never starts an engine or writes to a P1 result."""

import asyncio
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
sys.path.insert(0, str(LAB))

import engine  # noqa: E402  # Sets up the same paths as the lab runner.
import gpu_replay as gpu  # noqa: E402
import simulator  # noqa: E402
from p3b_scale.backend import Controller  # noqa: E402

CASES = LAB / "results/formal-same-state/2ef1de42332f/runs.csv"
NAME = "TripleKV-Oracle"
BATCH = 16


def issue_delay(gap, missing, page_us, queue_us, lead_us):
    """TripleKV Eq. 1, with S3/B approximated by missing pages times page_us."""
    return max(0, gap + queue_us - missing * page_us - lead_us)


def first_hint(turns, hot, cap, delta, queue_us):
    """Direct calculation for a fresh, all-suspended snapshot under lab tie rules."""
    missing = [t.pages - r for t, r in zip(turns, hot)]
    waits = [
        issue_delay(t.gap, m, delta, queue_us, delta) for t, m in zip(turns, missing)
    ]
    ready = [i for i, m in enumerate(missing) if m and not waits[i]]
    # Cold claims enter the lab FIFO immediately. Partial hits follow in input order.
    free = cap - sum(hot)
    # At issue time speculative reads may use ordinary LRU pages only.
    ordinary = [i for i, r in enumerate(hot) if r and waits[i]]
    for i in sorted(ready, key=lambda j: bool(hot[j])):
        count = min(BATCH, missing[i])
        left = max(0, count - free)
        drops = {}
        for j in ordinary:
            if not left:
                break
            drops[j] = min(hot[j], left)
            left -= drops[j]
        if not left:
            return waits, len(ready), (i, count), drops
    return waits, len(ready), None, {}


class Boundary(Exception):
    """Stop the P1 simulation at the first dispatch or before time advances."""


class FirstDecision:
    def __init__(self):
        self.read = None
        self.drops = {}

    def setup(self, hot):
        self.initial = hot.copy()

    def trim(self, i, left):
        self.drops[i] = self.initial[i] - left

    def start(self, i, offset, pages):
        self.read = (i, pages)
        raise Boundary

    def advance(self, when):
        raise Boundary


class RecordingHost:
    """L1 empty, private contiguous L2 prefixes. Record API intent only."""

    page = 64

    def __init__(self, cap, hot):
        self.capacity = cap
        self.hot = hot
        self.reads = []
        self.claims = []

    async def coverage(self, sid, ids):
        end = self.hot[int(sid)] * self.page
        return [], [(0, end)] if end else []

    async def request(self, route):
        if route != "/v1/kv/capabilities":
            raise ValueError(route)
        return {
            "experiment_pool": {
                "host_free_tokens": (self.capacity - sum(self.hot)) * self.page
            }
        }

    async def action(self, kind, sid, ids, **options):
        i = int(sid)
        length = len(ids)
        if kind == "prefetch":
            self.reads.append((i, length))
        elif kind == "pin" and options["mode"] == "acquire":
            self.claims.append((i, length, options["priority"]))
        else:
            raise ValueError((kind, options))
        return True


async def compare(turns, cap, delta):
    if not turns or any(t.gap <= 0 for t in turns):
        raise ValueError(
            "Initial snapshots require suspended sessions with a positive tool gap"
        )
    probe = FirstDecision()
    try:
        simulator.simulate(
            [[t] for t in turns],
            cap,
            delta,
            NAME,
            batch=BATCH,
            mode="soft",
            profile="paired",
            driver=probe,
        )
    except Boundary:
        pass
    else:
        raise RuntimeError("No first decision boundary")

    hot = probe.initial
    host = RecordingHost(cap, hot)
    plans = []

    def emit(event, **data):
        if event == "plan":
            plans.append(data["projection"])

    ctl = Controller(host, NAME, delta, BATCH, emit)
    for i, t in enumerate(turns):
        # No physical token contents are read in this backend. Slices retain exact lengths.
        ctl.wait(gpu.Wait(str(i), range(t.pages * host.page), t.gap, t.estimate))
    await ctl.tick()
    (plan,) = plans
    expected_reads = []
    if probe.read:
        i, count = probe.read
        expected_reads.append((i, (hot[i] + count) * host.page))

    missing = [t.pages - r for t, r in zip(turns, hot)]
    waits, eligible, read, drops = first_hint(turns, hot, cap, delta, 0)
    expected_claims = [
        (i, r * host.page, 20) for i, r in enumerate(hot) if r and not waits[i]
    ]
    row = Counter(
        snapshots=1,
        sessions=len(turns),
        missing=sum(m > 0 for m in missing),
        read=bool(probe.read),
        eviction=bool(probe.drops),
        claim=len(expected_claims),
        eligible_q0_ms=eligible,
        reference_errors=(read, drops) != (probe.read, probe.drops),
        gate_errors=sum(a != b for a, b in zip(plan["gate_us"], waits, strict=True)),
        decision_errors=plan["target"] != probe.read,
        victim_errors=plan["dropped"] != probe.drops,
        request_errors=host.reads != expected_reads,
        claim_errors=sorted(host.claims) != expected_claims,
    )
    for ms in (100, 1000):
        _, count, alt, _ = first_hint(turns, hot, cap, delta, ms * 1000)
        row[f"eligible_q{ms}_ms"] = count
        row[f"changed_read_q{ms}_ms"] = int(alt != read)
        row[f"deferred_read_q{ms}_ms"] = int(alt is None and read is not None)
    return row


def archived_actions():
    """The earlier low-concurrency client is a separate source, not this adapter."""
    base = LAB.parent / "redesign/gpu/runs"
    results = {}
    for path in sorted(base.glob(f"formal_*_{NAME}/attempt-001/client.jsonl")):
        status = json.loads(path.with_name("status.json").read_text(encoding="utf-8"))
        if status["status"] != "finished" or status["row"]["policy"] != NAME:
            raise ValueError(path)
        events = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        ]
        ends = {
            e["message_id"]: e["update"]["status"]
            for e in events
            if e["event"] == "action_end"
        }
        row = Counter(
            restores=status["row"]["restores"], sessions=status["row"]["concurrency"]
        )
        for e in events:
            if e["event"] == "api_rejection":
                row["rejected_" + e["operation"]] += 1
            if e["event"] != "action_submit":
                continue
            kind, details = e["kind"], e["details"]
            if kind == "prefetch":
                kind = (
                    details["source"]["tier"] + "_to_" + details["destination"]["tier"]
                )
            elif kind == "pin":
                kind += "_" + details["mode"]
            row[kind + "_" + ends.get(e["message_id"], "unknown")] += 1
        results[path.parent.parent.name] = row
    return results


async def main():
    sources = [
        Path(__file__).resolve(),
        CASES,
        LAB / "p3b_scale/backend.py",
        LAB / "p3b_scale/triple.py",
        Path(gpu.__file__),
        *map(engine.ROOT.joinpath, engine.sources(NAME)),
    ]
    hashes = {engine.relative(p): engine.sha(p) for p in sources}
    data = {engine.sha(p): p for p in (LAB / "datasets/holdout").glob("*.json.gz")}
    seen = set()
    groups: defaultdict[str, Counter[str]] = defaultdict(Counter)
    total: Counter[str] = Counter()
    errors = []
    with (
        CASES.open(encoding="utf-8", newline="") as f,
        patch.object(gpu, "clock", lambda: 0),
    ):
        for r in csv.DictReader(f):
            if r["condition"] in seen:
                continue
            seen.add(r["condition"])
            key = r["data_sha256"]
            _, packs = engine.dataset(data[key], key)
            n = int(r["n"])
            turns = [seq[int(r["turn"]) - 1] for seq in packs[r["pack"]][:n]]
            if len(turns) != n:
                raise ValueError("Incomplete input pack")
            row = await compare(turns, int(r["capacity"]), int(r["delta"]))
            if any(v for k, v in row.items() if k.endswith("_errors")):
                errors.append(r["condition"])
            groups[r["dataset"]].update(row)
            groups[f"N={n}"].update(row)
            total.update(row)
    if not seen or any(engine.sha(p) != hashes[engine.relative(p)] for p in sources):
        raise RuntimeError("Empty input or source changed during verification")
    report = dict(
        policy=NAME,
        batch=BATCH,
        total=total,
        groups=groups,
        failed_conditions=errors,
        legacy_only=archived_actions(),
        sha256=hashes,
    )
    (HERE / "summary.json").write_text(
        json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(total, indent=2))
    if errors:
        raise SystemExit(f"{len(errors)} failed conditions, see summary.json")


if __name__ == "__main__":
    asyncio.run(main())
