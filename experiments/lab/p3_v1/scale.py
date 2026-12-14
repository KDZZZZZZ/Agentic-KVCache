"""Single-wave extension to P3-v1. Only session count and client limits change."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from unittest.mock import patch

from .baseline import Baseline, HERE, _validate
from .runner import check_machine, measure, read_result, require, save_result, score_gpu
from .runtime import activate, candidate, sha

ROOT = HERE.parent / "unified/runs/v1-scale"
METHODS = ("Rank-Frontier", "MDD", "Ours", "MDD-Exact", "CacheWise", "TripleKV", "Native")
# Supplemental measurements never change the original 28-wave matrix or its archive.
SUPPLEMENTS = ("RF-Cut",)
INPUTS = {
    512: ("121c719836b4557d8b63cebf4872e655c120dbe3eb50b4d000d7d5c9d45259ab", 5107, 29614),
    1024: ("b46c5d4733476929df4e2054fdf9339e5d0eaa95b7dce79ed571f55998381e7c", 10181, 58958),
}
TIMEOUT = 1800


def http_session(size):
    """Match the frozen connector and increase only the per-POST timeout."""
    import aiohttp
    pool = aiohttp.TCPConnector(limit=size + 16, limit_per_host=0, keepalive_timeout=2)
    return aiohttp.ClientSession(connector=pool, timeout=aiohttp.ClientTimeout(total=TIMEOUT))


def resolve(base, label):
    if label in base.lock["policies"]:
        return label, dict(plugin=label, interface="control")
    return candidate(label)


def setup(base, stage, size, label):
    from unified.executor.reclamation import protocol
    from unified.protocols.trial import workload, engine
    name, source = resolve(base, label)
    rule = protocol(name, base.lock["reclaim"])
    spec = {k: base.lock[k] for k in ("pack", "tier", "repeat", "reclaim", "max_running", "admission")}
    spec.update(backend="sglang", size=size, policy=name, respect_order=rule.respect_order,
                profile=base.gpu["options"]["profile"])
    group = workload(spec)
    require(engine.digest(group) == INPUTS[size][0], "unexpected cohort or workload")
    key = dict(version="P3-v1-scale", release=base.lock["release"]["sha256"],
               binding=sha(HERE / "binding.py"), stage=stage, size=size, input=INPUTS[size][0],
               effective_reclaim=rule.mode, respect_order=rule.respect_order, **source)
    if stage == "b":
        key["timeout_s"] = TIMEOUT
        spec.update(engine=base.gpu["options"]["engine"], http_timeout_s=TIMEOUT)
    if label in base.lock["policies"]:
        stamp = (base.host if stage == "a" else base.gpu["options"])["rust"]
        key["rust"] = {k: stamp[k] for k in ("compiler", "source")}
    return key, spec, group


def validate(key, row, reference=None):
    size, stage = key["size"], key["stage"]
    require(row["input"] == key["input"] and row["decisions"] > 0, "incorrect input or empty audit")
    _validate(stage, size, row, reference or row)
    if stage == "a":
        require(row["available_pages"] == 320 and row["peak_running"] <= 16
                and row["admission_us"] - row["ready_us"] == row["queue_us"]
                and (row["written_pages"], row["verified_pages"]) == INPUTS[size][1:]
                and all(row[k] == key[k] for k in ("effective_reclaim", "respect_order")),
                "incorrect host capacity, pages, timing or rule")


def result_path(key):
    return ROOT / key["stage"] / str(key["size"]) / key["plugin"]


def frozen_reference(base, stage, size):
    key, _, _ = setup(base, stage, size, "Rank-Frontier")
    folder = result_path(key)
    path = folder / "result.json"
    manifest = json.loads((HERE / "results/scale-v1/manifest.json").read_bytes())
    entry = manifest["results"][path.relative_to(ROOT).as_posix()]
    require(manifest["parent"] == base.lock and manifest["protocol"] == key["version"]
            and entry["identity"] == key and sha(path) == entry["sha256"], "scale reference changed")
    row = read_result(folder, key)
    validate(key, row)
    return folder, entry["sha256"], row


def recovery(folder, key, spec):
    """A completed GPU log can be audited after interruption without another wave."""
    finished = list(folder.glob("*/attempt-*/finished.json"))
    if (folder / "result.json").exists() or not finished:
        return None
    require(key["stage"] == "b" and len(finished) == 1, "ambiguous completed measurement")
    from unified.protocols.trial import identify, workload
    saved = json.loads(finished[0].read_bytes())["fingerprint"]
    if "rust" in key:
        stamp = saved["spec"]["rust"]
        require(all(stamp[k] == v for k, v in key["rust"].items()), "different Rust kernel")
        spec = dict(spec, rust=stamp)
    require(identify(workload(spec), spec) == saved, "orphan log is from another protocol")
    return finished[0].parent


def run_one(base, key, spec, group, folder, settings, kernel, pending):
    from unified.backends.sglang import client
    label, size, stage = key["plugin"], key["size"], key["stage"]
    if pending:
        row, evidence = score_gpu(folder, pending)
    else:
        require(shutil.disk_usage(settings["storage"]).free > INPUTS[size][1] * base.host["page_bytes"]
                + 5 * 1024**3, "insufficient storage for KV and logs")
        require(not (folder / "pending.jsonl.gz").exists(), "inspect unscored host log before retrying")
        if "rust" in key:
            require(all(kernel[1][k] == v for k, v in key["rust"].items()), "different Rust compiler/source")
            spec["rust"] = kernel[1]
        with patch.object(client, "http_session", http_session):
            row, evidence = measure(stage, folder, spec, group, settings, kernel[0] if "rust" in key else None)
    source = resolve(base, label)[1]
    require(all(key[k] == v for k, v in source.items()), "planner changed")
    row["input"] = key["input"]
    validate(key, row)
    save_result(folder, key, row, evidence)
    return row


def process(args, base, tmp):
    activate(base, args.stage, tmp)
    from unified.policies.fast import compile_kernel
    settings: dict | None = None
    kernel = None
    for size in args.sizes:
        reference = None
        if set(args.policies).intersection(SUPPLEMENTS):
            _, _, reference = frozen_reference(base, args.stage, size)
        for label in args.policies:
            key, spec, group = setup(base, args.stage, size, label)
            folder = result_path(key)
            pending = recovery(folder, key, spec)
            row = None if pending else read_result(folder, key)
            status = "cached" if row else "audit" if pending else "missing"
            print(time.strftime("%F %T"), args.stage, size, label, status, flush=True)
            if row is None and args.command == "run":
                if settings is None:
                    settings = {s: Path(os.environ[s.upper()]).resolve() for s in ("storage", "runtime", "model")}
                    settings["port"] = 31077
                    check_machine(base, args.stage, settings)
                if kernel is None and "rust" in key:
                    path = tmp / "order.so"
                    kernel = path, compile_kernel(path)
                folder.mkdir(exist_ok=True, parents=True)
                marker = folder / "running"
                # The process lock already excludes live runs. Recover a stale marker after interruption.
                marker.touch()
                try:
                    require(not (folder / "result.json").exists(), "already measured")
                    row = run_one(base, key, spec, group, folder, settings, kernel, pending)
                finally:
                    marker.unlink()
            if row:
                validate(key, row, reference)
                reference = row
                print("verified", label, row["n"], "ready_s", row["ready_us"]/1e6,
                      "ttft_s", row["first_us"]/1e6 if args.stage == "b" else "-",
                      "decisions", row["decisions"], flush=True)
            elif args.command == "verify":
                raise FileNotFoundError(folder)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("plan", "run", "verify"))
    p.add_argument("--stage", choices=("a", "b"), required=True)
    p.add_argument("--sizes", type=int, nargs="+", choices=INPUTS, default=list(INPUTS))
    p.add_argument("--policies", nargs="+", choices=METHODS + SUPPLEMENTS, default=METHODS)
    args = p.parse_args()
    if args.command == "run":
        import fcntl
        ROOT.mkdir(parents=True, exist_ok=True)
        with (ROOT / "lock").open("a") as lock, tempfile.TemporaryDirectory() as tmp:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            process(args, Baseline(), Path(tmp))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            process(args, Baseline(), Path(tmp))


if __name__ == "__main__":
    main()
