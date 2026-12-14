"""Execution-only fallback order. Never rewrite or rescore the planner's output."""
from typing import NamedTuple

MODES = ("plan", "lru", "miss-lru")


class Protocol(NamedTuple):
    mode: str = "plan"
    respect_order: bool = False


def protocol(name, mode):
    if mode not in MODES:
        raise ValueError(f"unknown reclamation protocol: {mode}")
    # Only the lab order planners lack their own replacement policy.
    # Native already supplies LRU. Paper and external plugins own their ranks.
    if mode == "plan" or name not in ("Ours", "MDD", "MDD-Base"):
        return Protocol()
    return Protocol(mode, name == "Ours")


def ordered_keys(rows, plan, mode, *, target=None, respect_order=False):
    """Pending candidates only. Dictionary order is the original P1 input index."""
    if not plan:
        return ()
    exclude = {target}
    if respect_order and target is not None:
        exclude.update(plan.read_order[:plan.read_order.index(target)])
    if mode in ("plan", "miss-plan"):  # miss-plan is used only for offline attribution.
        keys = [k for k in plan.eviction_priority if k not in exclude and rows[k].phase == "waiting"]
    elif mode in ("lru", "miss-lru"):
        keys = [k for k, r in rows.items() if r.phase == "waiting" and k not in exclude]
        keys.sort(key=lambda k: rows[k].touched)
    else:
        raise ValueError(f"unknown victim order: {mode}")
    if mode.startswith("miss-"):
        keys.sort(key=lambda k: rows[k].ready)
    return tuple(keys)
