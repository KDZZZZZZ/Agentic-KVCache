from unified.core.state import Snapshot
from unified.core.policy import feedback
from .invariants import validate


def parity(rows, policy):
    count = 0
    for e in rows:
        if e["kind"] != "decision":
            feedback(policy, e)
            continue
        count += 1
        s = Snapshot.decode(e["snapshot"])
        validate(s)
        p = policy.decide(s)
        p.validate(s)
        if not (e["version"] == s.version == count and e["at"] == s.now and p.encode() == e["plan"]):
            raise ValueError(f"decision mismatch at {count}")
    if not count:
        raise ValueError("empty log")
    return count
