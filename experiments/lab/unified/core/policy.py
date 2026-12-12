from typing import Protocol
from .plan import Plan
from .state import Snapshot


class SchedulingPolicy(Protocol):
    def decide(self, snapshot: Snapshot) -> Plan: ...


def feedback(policy, event):
    observe = getattr(policy, "observe", None)
    if observe:
        observe(event)
