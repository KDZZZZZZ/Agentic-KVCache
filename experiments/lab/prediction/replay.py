"""Perturb forecasts once per suspension, never the event trace or score."""
from functools import lru_cache
from pathlib import Path
import hashlib
import importlib.util
import subprocess
import tempfile
from unittest.mock import patch

import engine as e

HERE = Path(__file__).resolve().parent
PATCH = HERE / "forecast.patch"
SIMULATOR = Path(e.simulator.__file__)
LOCKED_SIMULATOR = "4602da32a4b8e01c27347acf8068be8edc601fa81df316212e778c60ce011706"


@lru_cache(maxsize=1)
def simulator():
    """Load an isolated, checked patch so the original simulator and P1 keys stay intact."""
    if e.sha(SIMULATOR) != LOCKED_SIMULATOR:
        raise ValueError("P1 simulator version changed")
    with tempfile.TemporaryDirectory(prefix="p1e-") as d:
        p = Path(d) / "simulator.py"
        p.write_bytes(SIMULATOR.read_bytes())
        subprocess.run(["git", "apply", str(PATCH)], cwd=d, check=True)
        loader = importlib.util.spec_from_file_location("p1e_simulator", p)
        if not loader or not loader.loader:
            raise ImportError(p)
        module = importlib.util.module_from_spec(loader)
        loader.loader.exec_module(module)
    return module


def estimate(value, pct, seed, identity):
    """Uniform relative jitter on an integer grid, or a fixed signed bias at seed 0."""
    if not pct:
        return value
    if seed:
        bits = hashlib.sha256(f"{seed}/{identity}".encode()).digest()
        direction = int.from_bytes(bits[:8], "big") % 20001 - 10000
    else:
        direction = 10000
    return (value * (1_000_000 + pct * direction) + 500_000) // 1_000_000


@lru_cache(maxsize=512)
def predictions(path, data_hash, pack, n, gap_pct, hold_pct, seed):
    doc, _ = e.dataset(path, data_hash)
    values = []
    for session in doc["sets"][pack][:n]:
        turns = []
        for i, row in enumerate(session["records"]):
            identity = f"{data_hash}/{session['session_id']}/{i}"
            turns.append((estimate(row["gap_us"], gap_pct, seed, identity + "/gap"),
                          estimate(row["u_hat_us"], hold_pct, seed, identity + "/hold")))
        values.append(tuple(turns))
    return tuple(values)


def run(task):
    spec, path, plugin = task
    noise = spec.get("prediction")
    if not noise:
        return e.run(task)
    case = spec["case"]
    forecasts = predictions(path, case["data_sha256"], case["pack"], case["n"],
                            noise["gap_pct"], noise["hold_pct"], noise["seed"])
    if e.digest(forecasts) != noise["forecast_sha256"]:
        raise ValueError("prediction vector changed")
    config = dict(spec["execution"], forecasts=forecasts)
    # engine.run still dispatches each native method or plugin. No change
    # is made to any policy implementation or to the loaded ground truth.
    with patch.object(e, "simulator", simulator()):
        return e.run((dict(spec, execution=config), path, plugin))
