"""Frozen client inputs for six recoveries on the local Qwen2.5-1.5B system."""
import random

from .copilot import PAGE, dataset, wave

TURNS = 6
# The first 64 calibration sessions occupy 626 pages. Keep both pools fixed as C grows.
HOST_PAGES = {"tight": 320, "loose": 640}


def _inputs(session, targets):
    """The two calls on either side of gap i share exactly targets[i] pages."""
    rng = random.Random(session["sid"])
    prefix = session["prefix"]
    calls = []
    for i, target in enumerate([*targets, 0]):
        if i:
            prefix = prefix[:targets[i - 1] * PAGE]
            # A separate token range per extension prevents resurrecting an old branch.
            lo = i * 15000
            prefix.extend(rng.randrange(lo, lo + 15000) for _ in range(target * PAGE - len(prefix)))
        tail = 16 + i * 8
        calls.append(prefix + list(range(tail, tail + 8)))
    return calls


def chain(pack, size, tier):
    if size < 1 or tier not in HOST_PAGES:
        raise ValueError("invalid chain size or host tier")
    group = wave(pack, size)
    group.update(turns=TURNS, tier=tier, gpu=160, host=HOST_PAGES[tier])
    for session, source in zip(group["sessions"], dataset()[pack][:size], strict=True):
        records = source["records"]
        if len(records) != TURNS or any(r["gap_us"] < 0 for r in records):
            raise ValueError("expected six nonnegative tool gaps")
        targets = [min(16, max(4, round(r["n_pages"] / 64))) for r in records]
        session.update(gaps=[r["gap_us"] for r in records], targets=targets,
                       inputs=_inputs(session, targets))
    return group
