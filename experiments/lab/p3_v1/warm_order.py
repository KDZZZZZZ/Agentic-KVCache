"""Load the selected C++ order plugin at policy construction, before the barrier."""
import os
from pathlib import Path

from unified.protocols.baseline import engine

path = Path(os.environ["P3_V1_ORDER_PLUGIN"]).resolve(strict=True)
plugin = engine.plugin(path, engine.sha(path))
DEPENDENCIES = (path, *(path.parent / f for f in plugin.DEPENDENCIES))

import kv_order_search  # noqa: E402  (the plugin selects its own order-search path)

kv_order_search._kernel()
decide = plugin.decide
