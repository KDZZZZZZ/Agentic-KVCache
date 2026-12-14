"""Preserve the P1d paper baselines' execution rules under noisy predictions."""
from math import inf
from unittest.mock import patch

import fast_mia
from paper_policies import PaperState
from . import replay


class DemandOnly(PaperState):
    def observe(self, pending, n, hot, due, now, gates):
        # Continuum estimates protection using the predicted gap in layout().
        # Its only read trigger is the actual arrival in the event loop. A
        # passed prediction must not create a one-microsecond wake-up loop.
        for i in pending:
            gates[i] = now if due[i] <= now else inf


def run(task):
    spec = task[0]
    if spec["method"] == "Continuum":
        with patch.object(replay.simulator(), "PaperState", DemandOnly):
            return replay.run(task)
    if spec["method"] == "MIA-style":
        if replay.e.sha(fast_mia.SOURCE) != spec["mia_source"]:
            raise ValueError("P1d MIA scoring implementation changed")
        with patch.object(PaperState, "mia", fast_mia.quick):
            return replay.run(task)
    return replay.run(task)
