"""Prepare Ours and Dynasearch outside the timed interval in both P3 processes."""

import os
from pathlib import Path

from unified.protocols.baseline import engine

path = Path(os.environ["P3_V1_ORDER_PLUGIN"]).resolve(strict=True)
plugin = engine.plugin(path, engine.sha(path))
DEPENDENCIES = (path, *(path.parent / f for f in plugin.DEPENDENCIES))

plugin.ours_seed_order.prepare()
decide = plugin.decide
