"""Scheduler-thread callbacks installed by the single pinned adapter."""
import json
from pathlib import Path
from time import monotonic_ns
from unified.core.events import Recorder
from unified.executor.scheduler import Scheduler
from unified.executor.reclamation import protocol
from unified.policies.registry import policy
from unified.protocols.copilot import requests
from unified.protocols.trial import write
from .chain_owner import Chain
from .observation import moving
from .physical import Physical


def clock():
    return monotonic_ns() // 1000


class LiveLog(Recorder):
    def __init__(self, path, anchor, backend):
        super().__init__(path)
        self.anchor, self.backend = anchor, backend

    def emit(self, kind, at, version, **fields):
        # Preserve both the decision clock and actual wall receipts.
        if kind == "publish":
            start, end = self.backend.last_io
            fields.update(get_start_us=start - self.anchor, get_end_us=end - self.anchor)
        return super().emit(kind, at, version, wall_us=clock() - self.anchor, **fields)


class Owner:
    def __init__(self, scheduler, path):
        cfg = json.loads(Path(path).read_text())
        self.dest = Path(path).parent
        self.group = cfg["group"]
        self.policy = policy(cfg["policy"], cfg.get("kernel"))
        self.reclaim = protocol(cfg["policy"], cfg.get("reclaim", "plan"))
        self.chain = Chain(self.group, self.dest) if "turns" in self.group else None
        sessions = self.group["sessions"]
        self.lookup = (self.chain.lookup if self.chain else
                       {"restore-" + r["key"]: (r["key"], 0) for r in sessions})
        if self.chain:
            sessions = [dict(key=r["key"], sid=r["sid"], prefix=[]) for r in sessions]
        self.backend = Physical(scheduler, sessions)
        scheduler.tree_cache.unified_kv = self
        self.backend.tree.unified_kv = self.backend
        self.anchor = self.state = None
        self.moves = {}
        self.next_probe = 0
        self.finished = False

    def managed(self, req):
        return req.rid in self.lookup

    def order(self, candidates):
        """Reorder a copy of managed slots only. Native admission still decides."""
        self.moves = {}
        mode = self.group.get("admission", "fcfs")
        s = self.state
        if not self.chain or mode == "fcfs" or not s or not s.ready:
            return candidates
        positions, other = [], []
        ready: list = []
        initial = 0
        for i, req in enumerate(candidates):
            if not self.managed(req):
                continue
            positions.append(i)
            key, turn = self.lookup[req.rid]
            if (turn and key in s.ready and s.rows[key].turn == turn
                    and s.rows[key].phase == "waiting"):
                self.moves[key] = dict(overtaken_initial=initial, ready_shift=len(ready))
                ready.append(req)
            else:
                initial += int(turn == 0)
                other.append(req)
        if not ready:
            return candidates
        if mode == "plan":
            rank = {k: i for i, k in enumerate(s.plan.read_order)}
            ready.sort(key=lambda req: rank[self.lookup[req.rid][0]])
        for i, req in enumerate(ready):
            self.moves[self.lookup[req.rid][0]]["ready_shift"] -= i
        ordered = list(candidates)
        for i, req in zip(positions, ready + other, strict=True):
            ordered[i] = req
        return ordered

    def allow(self, req):
        # A completed HTTP warmup can still hold every evictable host slot.
        # SGLang skips a write-through that cannot allocate, without retry.
        if self.state is None and req.rid.startswith("warm-"):
            cache = self.backend.cache
            return not (cache.ongoing_write_through or cache.ongoing_backup)
        if not self.managed(req):
            return True
        if not self.state:
            return False
        key, turn = self.lookup[req.rid]
        if self.chain and turn == 0:
            return self.chain.allow(key, turn, self.state)
        if key not in self.state.ready:
            return False
        row = self.state.rows[key]
        if turn != row.turn:
            return False
        if row.phase != "waiting":
            raise RuntimeError("retraction or duplicate request")
        if self.chain and not self.chain.allow(key, turn, self.state):
            return False
        if not self.backend.observe(row).ready:
            self.state.dirty.add("admission_miss")
            return False
        return True

    def admitted(self, req):
        if self.managed(req):
            if self.state is None:
                raise RuntimeError("batch entry before start")
            k, turn = self.lookup[req.rid]
            if self.chain:
                self.chain.admitted(k, turn, self.state)
                if not turn:
                    return
            expected = self.state.rows[k].pages * self.backend.page
            if req.prefix_len < expected:
                raise RuntimeError(f"unexpected prefix recomputation at {k}")
            self.state.admit(k, clock() - self.anchor)
            self.state.emit("batch_entry", key=k, prefix_tokens=req.prefix_len,
                            host_load_tokens=req.host_loaded_length, **self.moves.get(k, {}))

    def released(self, req):
        if self.managed(req):
            if self.state is None:
                raise RuntimeError("release before start")
            k, turn = self.lookup[req.rid]
            if self.chain:
                self.chain.release(k, self.backend)
            if not self.chain or turn:
                self.state.release(k, clock() - self.anchor)

    def complete(self):
        last = self.group.get("turns", 0)
        return self.state is not None and all(
            r.phase == "idle" and r.turn == last for r in self.state.rows.values())

    def tick(self):
        if self.finished:
            return
        current = clock()
        if self.state is None:
            if current < self.next_probe:
                return
            self.next_probe = current + 10000
            if not (self.dest / "armed").exists() or (not self.chain and not self.backend.durable()):
                return
            self.anchor = clock()
            recorder = LiveLog(self.dest / "events.jsonl.gz", self.anchor, self.backend)
            g = self.group
            rows = self.chain.initial() if self.chain else requests(g)
            self.state = Scheduler(rows, self.backend, self.policy, recorder, g["page_us"], g["batch"], self.reclaim)
            if self.chain and (self.state.gpu.capacity, self.state.host.capacity) != (g["gpu"], g["host"]):
                raise RuntimeError(f"wrong capacity: {self.state.gpu.capacity}, {self.state.host.capacity}")
            write(self.dest / "barrier.json", dict(anchor=self.anchor, storage_pages=self.backend.total,
                                                   reclaim=self.reclaim.mode, respect_order=self.reclaim.respect_order,
                                                   gpu=self.state.gpu.capacity, host=self.state.host.capacity))
        s = self.state
        now = clock() - self.anchor
        for row in tuple(s.rows.values()):
            if row.phase == "releasing" and not any(moving(n) for _, _, n in self.backend.path(row.key)):
                s.released(row.key, now)
        if self.chain:
            self.chain.register(s, now, self.anchor)
        s.tick(clock() - self.anchor)
        if self.complete() and (not self.chain or self.chain.drained(self.backend)):
            s.complete()
            s.recorder.close()
            self.backend.close()
            if self.chain:
                self.chain.channel.close()
            self.finished = True
            write(self.dest / "drained.json", dict(events=s.recorder.sequence,
                  storage_pages=len(self.chain.expected) if self.chain else self.backend.total))
