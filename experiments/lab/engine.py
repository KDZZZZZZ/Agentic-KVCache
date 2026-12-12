"""One isolated planner/case. Keep reporting code outside the execution fingerprint."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import methods
import page
import run as cpu
import simulator

LAB = Path(__file__).resolve().parent
ROOT = LAB.parents[1]
EXTERNAL = cpu.PRIMARY[:-1]
BASE_DATA = ("lmcache", "freeinference", "tracelab")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


@lru_cache(maxsize=8)
def dataset(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Input changed during experiment: {path}")
    return cpu.load_dataset(path)


@lru_cache(maxsize=64)
def plugin(path, expected):
    # Execute the exact Python source even after same-length edits in the same second.
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != expected:
        raise ValueError(f"Plugin changed during experiment: {path}")
    module = ModuleType(f"planner_{expected}")
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    if not callable(getattr(module, "decide", None)):
        raise ValueError(f"{path}: missing decide(jobs, capacity, delta)")
    return module


def sources(name, extension=None):
    paths = [
        LAB / "engine.py",
        methods.CPU / "run.py",
        methods.ARCHIVE / "simulator.py",
        methods.ARCHIVE / "policies.py",
        methods.ARCHIVE / "paper_policies.py",
    ]
    if extension:
        mod = plugin(extension, sha(extension))
        paths.extend([extension, methods.ARCHIVE / "page.py"])
        paths.extend((extension.parent / dep).resolve() for dep in getattr(mod, "DEPENDENCIES", ()))
    else:
        paths.extend(methods.sources(name))
    return {relative(p): sha(p) for p in sorted(set(paths))}


def execution(name, matched, turn, batch):
    if (turn or matched) and name in EXTERNAL:
        raise ValueError(f"{name}: use native replay for external policies, MDD-Exact for matched order")
    dispatch = methods.policy(name) if name in methods.NAMES else "Ours"
    if turn:
        return dict(mode="ordered", turn=turn)
    controls = matched or dispatch == "Ours"
    return dict(
        mode="paired-soft",
        turn=0,
        batch=batch,
        policy=dispatch,
        refresh_on_return=controls,
        respect_order=controls,
    )


def run(task):
    spec, path, extension = task
    case, name, config = spec["case"], spec["method"], spec["execution"]
    if sources(name, extension) != spec["sources"]:
        raise ValueError("Source changed during experiment, restart to replan.")
    _, packs = dataset(path, case["data_sha256"])
    seq = packs[case["pack"]][: case["n"]]
    cap, delta = case["capacity"], case["delta"]
    custom = plugin(extension, spec["sources"][relative(extension)]) if extension else None

    def choose(_policy, jobs, capacity, step):
        if not custom:
            return methods.decide(name, jobs, capacity, step)
        choice = custom.decide(tuple(jobs), capacity, step)
        size = len(jobs)
        if (
            sorted(choice.order) != list(range(size))
            or len(choice.keep) != size
            or len(choice.delay) != size
            or any(type(k) is not int or not 0 <= k <= j[1] for k, j in zip(choice.keep, jobs))
            or any(type(d) is not int or d < 0 for d in choice.delay)
        ):
            raise ValueError(f"{name}: invalid order, keep, or delay")
        return choice

    if config["turn"]:
        states = [s[config["turn"] - 1] for s in seq]
        hot = simulator.warm([s.pages for s in states], cap)
        jobs = [(s.pages, r, s.gap, s.estimate) for s, r in zip(states, hot)]
        order = choose(None, jobs, cap, delta).order
        return {"ordered_J_us": page.fixed(jobs, cap, order, delta).cost}
    options = {k: v for k, v in config.items() if k not in ("mode", "turn")}
    if name in cpu.POLICIES:
        out = simulator.simulate(seq, cap, delta, profile="paired", mode="soft", **options)
    else:
        # Workers are processes. The original simulator binding is always restored.
        with patch.object(simulator, "decide", choose):
            out = simulator.simulate(seq, cap, delta, profile="paired", mode="soft", **options)
    return {k: out[k] for k in METRICS}


METRICS = ("J_us", "recoveries", "read_pages", "replans", "plan_cpu_ms", "makespan_us", "sum_jct_us")
