from pathlib import Path
from unified.core.plan import Plan
from .lab import LabPolicy, engine
from paper_policies import PaperState  # from the pinned lab path

P1 = {"Native": "A", "TripleKV": "TripleKV-Oracle", "CacheWise": "CacheWise",
      "MDD": "MDD-Base", "Ours": "Ours"}


class Native:
    def decide(self, s):
        keys = tuple(r.key for r in sorted(s.pending, key=lambda r: r.due))
        victims = tuple(r.key for r in sorted(s.pending, key=lambda r: r.touched))
        return Plan(s.version, keys, dict.fromkeys(keys, 0), victims, (),
                    {r.key: max(0, r.due - s.now) for r in s.pending})


class Paper:
    """Reuse P1's live gate, queue, protection, TTL and replacement rules."""
    def __init__(self, name):
        self.name, self.rule, self.index = name, None, {}

    def observe(self, e):
        key = e.get("key")
        if key not in self.index:
            return
        i, now = self.index[key], e["at"]
        if e["kind"] == "issue":
            self.rule.read_started(i, now, e["due"])
        elif e["kind"] == "publish":
            self.rule.read_done(i, now)
        elif e["kind"] == "admit":
            self.rule.end_turn(i, now)
        elif e["kind"] == "evict" and e["tier"] == "gpu":
            self.rule.triple.l1_evict(i, now)

    def decide(self, s):
        rows = s.requests
        if self.rule is None:
            self.index = {r.key: i for i, r in enumerate(rows)}
            self.rule = PaperState(self.name, len(rows), s.page_us, paired=True)
        if any(self.index[r.key] != i for i, r in enumerate(rows)):
            raise ValueError("wave identity changed")
        rule, now = self.rule, s.now
        pending = [i for i, r in enumerate(rows) if r.phase == "waiting"]
        n, hot = [r.pages for r in rows], [r.covered for r in rows]
        due, touched = [r.due for r in rows], [r.touched for r in rows]
        gates, zero = [0] * len(rows), [0] * len(rows)
        old = set(rule.admitted)
        rule.observe(pending, n, hot, due, now, gates)
        for i in rule.admitted.keys() - old:
            if rows[i].gpu:
                rule.triple.claim(i, now, l1=True, l2=bool(rows[i].host))
        eligible = [i for i in pending if hot[i] < n[i] and gates[i] <= now]
        order = sorted(pending, key=lambda i: (due[i], i))
        first = rule.select(eligible, due, gates, now) if eligible else order[0]
        order.remove(first)
        order.insert(0, first)
        live = [i for i in pending if hot[i]]
        drops, _ = rule.evictions(first, sum(hot), live, n, hot, zero, due, now, touched)
        victims = [*drops, *(i for i in reversed(order) if i not in drops)]
        keep = {rows[i].key: rows[i].host if i in live and i not in drops else 0 for i in pending}
        keys = tuple(rows[i].key for i in order)
        return Plan(s.version, keys, keep, tuple(rows[i].key for i in victims), keys,
                    {rows[i].key: max(0, gates[i] - now) for i in pending})


def policy(name, kernel=None):
    if name == "Native":
        return Native()
    if name in ("TripleKV", "CacheWise"):
        return Paper(P1[name])
    if name.startswith(("p1:", "snapshot:")):
        path = Path(name.split(":", 1)[1]).resolve(strict=True)
        if name.startswith("p1:"):
            return LabPolicy(path.stem, path)
        plugin = engine.plugin(path, engine.sha(path))
        return plugin.create() if hasattr(plugin, "create") else plugin
    return LabPolicy(P1.get(name, name), kernel=kernel)
