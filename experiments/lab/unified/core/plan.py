from dataclasses import dataclass
from .state import Snapshot


@dataclass(frozen=True)
class Plan:
    snapshot_version: int
    read_order: tuple[str, ...]
    retention: dict[str, int]  # absolute host prefix
    eviction_priority: tuple[str, ...]  # first victim first
    prefetch: tuple[str, ...]
    delays: dict[str, int]  # relative to snapshot.now

    def validate(self, s: Snapshot):
        if self.snapshot_version != s.version:
            raise ValueError("stale_plan")
        by_key = {r.key: r for r in s.pending}
        for keys in (self.read_order, self.retention, self.eviction_priority, self.delays):
            if len(keys) != len(by_key) or set(keys) != by_key.keys():
                raise ValueError("plan must cover all waiting keys exactly once")
        if len(set(self.prefetch)) != len(self.prefetch) or not set(self.prefetch) <= by_key.keys():
            raise ValueError("invalid hints")
        for k, r in by_key.items():
            keep, delay = self.retention[k], self.delays[k]
            if type(keep) is not int or not 0 <= keep <= r.host or type(delay) is not int or delay < 0:
                raise ValueError("invalid retention or delay")

    def encode(self):
        return {k: list(v) if isinstance(v, tuple) else v for k, v in vars(self).items()}
