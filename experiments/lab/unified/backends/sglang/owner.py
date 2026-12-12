"""Scheduler-thread callbacks installed by the single pinned adapter."""
import json
from pathlib import Path
from time import monotonic_ns
from unified.core.events import Recorder
from unified.executor.scheduler import Scheduler
from unified.policies.registry import policy
from unified.protocols.copilot import requests
from unified.protocols.trial import write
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
        self.backend = Physical(scheduler, self.group["sessions"])
        self.lookup = {"restore-" + r["key"]: r["key"] for r in self.group["sessions"]}
        scheduler.tree_cache.unified_kv = self
        self.backend.tree.unified_kv = self.backend
        self.anchor = self.state = None
        self.next_probe = 0
        self.finished = False

    def managed(self, req):
        return req.rid in self.lookup

    def allow(self, req):
        if not self.managed(req):
            return True
        key = self.lookup[req.rid]
        if not self.state or key not in self.state.ready:
            return False
        row = self.state.rows[key]
        if row.phase != "waiting":
            raise RuntimeError("retraction or duplicate request")
        if not self.backend.observe(row).ready:
            self.state.dirty.add("admission_miss")
            return False
        return True

    def admitted(self, req):
        if self.managed(req):
            k = self.lookup[req.rid]
            expected = self.state.rows[k].pages * self.backend.page
            if req.prefix_len < expected:
                raise RuntimeError(f"unexpected prefix recomputation at {k}")
            self.state.admit(k, clock() - self.anchor)
            self.state.emit("batch_entry", key=k, prefix_tokens=req.prefix_len,
                            host_load_tokens=req.host_loaded_length)

    def released(self, req):
        if self.managed(req):
            self.state.release(self.lookup[req.rid], clock() - self.anchor)

    def tick(self):
        if self.finished:
            return
        current = clock()
        if self.state is None:
            if current < self.next_probe:
                return
            self.next_probe = current + 10000
            if not (self.dest / "armed").exists() or not self.backend.durable():
                return
            self.anchor = clock()
            recorder = LiveLog(self.dest / "events.jsonl.gz", self.anchor, self.backend)
            g = self.group
            self.state = Scheduler(requests(g), self.backend, self.policy, recorder, g["page_us"], g["batch"])
            write(self.dest / "barrier.json", dict(anchor=self.anchor, storage_pages=self.backend.total,
                                                   gpu=self.state.gpu.capacity, host=self.state.host.capacity))
        s = self.state
        now = clock() - self.anchor
        for row in tuple(s.rows.values()):
            if row.phase == "releasing" and not any(moving(n) for _, _, n in self.backend.path(row.key)):
                s.released(row.key, now)
        s.tick(now)
        if all(r.phase == "idle" for r in s.rows.values()):
            s.complete()
            s.recorder.close()
            self.backend.close()
            self.finished = True
            write(self.dest / "drained.json", dict(events=s.recorder.sequence))
