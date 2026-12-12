"""P3b barrier inputs and one-turn paired P1 reference."""
from functools import lru_cache
import gzip
import json
import random
from unittest.mock import patch
from unified.core.state import RequestState
from unified.policies.registry import P1
from .baseline import DATA, GPU_CONFIG, engine

PAGE = 64
SIZES = (64, 128, 256)
PACKS = ("test1", "test2", "test3")
CONFIG = json.loads(GPU_CONFIG.read_text())


@lru_cache(maxsize=1)
def dataset():
    return json.loads(gzip.decompress(DATA.read_bytes()))["sets"]


def wave(pack, size):
    group = []
    for i, session in enumerate(dataset()[pack][:size]):
        sid, record = session["session_id"], session["records"][0]
        pages = min(16, max(4, round(record["n_pages"] / 64)))
        rng = random.Random(sid)
        group.append(dict(key=f"s{i}", sid=sid, due=record["gap_us"], pages=pages,
                          estimate=CONFIG["service_us_by_bucket"][0],
                          prefix=[rng.randrange(100, 15000) for _ in range(pages * PAGE)]))
    if len({r["sid"] for r in group}) != size:
        raise ValueError("missing or duplicate session")
    pages = sum(r["pages"] for r in group)
    return dict(pack=pack, size=size, sessions=group, host=pages // 2, gpu=max(32, pages // 4),
                batch=CONFIG["batch"], page_us=CONFIG["page_us"])


def requests(group):
    return tuple(RequestState(r["key"], r["pages"], r["due"], r["estimate"],
                              touched=i - group["size"])
                 for i, r in enumerate(group["sessions"]))


def reference(group, name, opening):
    if name not in P1:
        return None
    method = P1[name]
    rows, simulator = requests(group), engine.simulator
    traces = [[simulator.Turn(r.pages, r.due, r.estimate, r.estimate)] for r in rows]
    opts = engine.execution(method, False, 0, group["batch"])
    opts.pop("mode")
    opts.pop("turn")
    def choose(_, jobs, capacity, delta):
        return engine.methods.decide(method, jobs, capacity, delta)
    with patch.object(simulator, "decide", choose):
        result = simulator.simulate(traces, opening.host.capacity, group["page_us"], actions=True,
                                    initial=[r.covered for r in opening.requests],
                                    profile="paired", mode="soft", **opts)
    waits = {rows[e["i"]].key: e["at"] - e["due"] for e in result["events"] if e["event"] == "resume"}
    if len(waits) != len(rows) or sum(waits.values()) != result["J_us"]:
        raise ValueError("incomplete reference")
    return waits
