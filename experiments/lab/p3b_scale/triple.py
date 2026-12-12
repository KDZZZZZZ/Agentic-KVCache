"""Translate a single HiCache wave into the CPU TripleKV-Oracle rule's events.

The engine owns physical replacement. The returned drops describe the rule's
intended victims among visible suspended prefixes, not confirmed evictions.
"""

import methods  # noqa: F401  # Same archived policy path as the P1 runner.
from paper_policies import PaperState, gate


class TripleAdapter:
    def __init__(self, delta, batch):
        self.rule = PaperState("TripleKV-Oracle", 0, delta, paired=True)
        self.batch = batch
        self.index: dict[str, int] = {}
        self.touched: list[int] = []
        self.due: dict[str, int] = {}
        self.arrived: set[str] = set()
        self.inflight: set[str] = set()
        self.gpu: dict[str, set[int]] = {}
        self.tracked: set[str] = set()

    def _key(self, sid):
        if sid not in self.index:
            self.index[sid] = len(self.index)
            self.rule.protected_until.append(-1)
            # Initial ties follow the deterministic warm sequence. Successful
            # reads, not polling the state, update the recency stamp.
            self.touched.append(-1)
        return self.index[sid]

    def observe(self, sid, gpu, host, due, now, page, *, pages=None):
        """Track inclusive L1 blocks. Without a total, defer admission to decide."""
        if sid in self.arrived:
            return
        key = self._key(sid)
        self.due[sid] = due

        def blocks(intervals):
            return {k for a, b in intervals for k in range((a + page - 1) // page, b // page)}

        current, local = blocks(gpu), blocks(host)
        queues = self.rule.triple
        if pages is not None and sid not in self.tracked:
            missing = max(0, pages - len(current | local))
            if gate(self.rule.name, missing, 0, due - now, self.rule.d) == 0:
                self.tracked.add(sid)
                for k in current:
                    queues.claim((sid, k), now, l1=True, l2=k in local)
        for k in self.gpu.get(sid, set()) - current:
            watched = queues.watch.get((sid, k), -1) > now
            queues.l1_evict((sid, k), now)
            if watched:
                # HiCache reads a cumulative prefix. Fold any watched page miss
                # into its session without extending an earlier hint's TTL.
                self.rule.admitted.setdefault(key, now)
        self.gpu[sid] = current

    def arrive(self, sid, now):
        self.arrived.add(sid)
        self.inflight.discard(sid)
        self.due.pop(sid, None)
        self.tracked.discard(sid)
        if sid in self.index:
            self.rule.end_turn(self.index[sid], now)
        for k in self.gpu.pop(sid, set()):
            self.rule.triple.consume((sid, k), now)

    def started(self, sid, now):
        if sid not in self.arrived:
            self.rule.read_started(self.index[sid], now, self.due[sid])
            self.inflight.add(sid)

    def done(self, sid, now):
        if sid in self.inflight:
            self.inflight.remove(sid)
            i = self.index[sid]
            self.touched[i] = now
            self.rule.read_done(i, now)

    def decide(self, sids, jobs, free, now):
        """Return job-indexed soft priority counts, one incremental read and diagnostics."""
        if len(sids) != len(jobs) or len(set(sids)) != len(sids) or free < 0:
            raise ValueError("Need aligned unique sessions and a nonnegative free page count")
        pos = {self._key(s): j for j, s in enumerate(sids) if s not in self.arrived}
        size = len(self.index)
        n, hot, due, gates, protect = ([0] * size for _ in range(5))
        for i, j in pos.items():
            n[i], hot[i], remaining, _ = jobs[j]
            due[i] = self.due[sids[j]] = now + remaining
        self.rule.observe(list(pos), n, hot, due, now, gates)
        eligible = [i for i in pos if n[i] > hot[i] and gates[i] <= now]
        target, drops, denied = None, {}, []
        while eligible:
            i = self.rule.select(eligible, due, gates, now)
            eligible.remove(i)
            critical = sum(n[k] - hot[k] for k in pos if k != i and due[k] <= now)
            read = self.rule.reserve(n[i] - hot[i], free, critical, self.batch, due[i] <= now)
            victims = [k for k in pos if k != i and hot[k]]
            candidate, ok = self.rule.evictions(
                i, max(0, read - free), victims, n, hot, protect, due, now, self.touched, read
            )
            if ok and read > 0 and free + sum(candidate.values()) >= read:
                target = (pos[i], read)
                drops = {pos[k]: v for k, v in candidate.items()}
                break
            denied.append(pos[i])

        priority = [0] * len(jobs)
        gate_us = [0] * len(jobs)
        for i, j in pos.items():
            gate_us[j] = gates[i] - now
            if self.rule.triple.rank(i, now, self.touched[i])[0]:
                priority[j] = hot[i] - drops.get(j, 0)
        return dict(priority=priority, target=target, dropped=drops, gate_us=gate_us, denied=denied)
