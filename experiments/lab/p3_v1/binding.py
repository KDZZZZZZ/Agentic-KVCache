"""Only in a candidate sandbox, bind an order-only plugin to its P1 execution role."""
from unified.executor.v1_rules import MODES, Protocol, ordered_keys, protocol as frozen_protocol
from unified.protocols.baseline import engine

__all__ = ["MODES", "Protocol", "ordered_keys", "protocol"]


def protocol(name, mode):
    # Snapshot plugins own their eviction priority. A P1 order plugin has no
    # eviction output and inherits the original Ours LRU and predecessor rules.
    if name.startswith("p1:"):
        name = "Ours"
    elif name in engine.methods.NAMES and name not in engine.methods.catalog.BASES:
        name = "Ours" if engine.methods.policy(name) == "Ours" else "MDD"
    return frozen_protocol(name, mode)
